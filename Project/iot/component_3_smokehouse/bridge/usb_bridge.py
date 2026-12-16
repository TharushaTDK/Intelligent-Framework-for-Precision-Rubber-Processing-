"""
Component 3 — Windows USB serial bridge (DEVELOPMENT ONLY).

Forwards the ESP32's USB serial bytes between a Windows COM port and the
Component 3 app running in the Android emulator (which reaches the host
loopback as 10.0.2.2). It is a transparent pipe: it never creates or edits
ESP32 replies, and an open COM port is never reported as a verified ESP32 —
the app's hello handshake decides that.

Security:
  * listens on 127.0.0.1 only;
  * the client must authenticate first with the session token
    (C3_BRIDGE_TOKEN, or a random one printed at start-up);
  * one client at a time; the COM port is opened exclusively;
  * only read-only protocol-v1 commands, and set_time (corrects the
    ESP32's clock), are forwarded by default;
    set_wifi, set_server, set_token and exit_provisioning (Wi-Fi setup
    with a device credential) are forwarded only when the person at this
    laptop starts the bridge with --allow-provisioning;
  * frame contents are never logged.

Usage:
  python usb_bridge.py --list
  python usb_bridge.py --port COM5
  python usb_bridge.py --port COM5 --allow-provisioning   (Wi-Fi setup only)
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import hmac
import json
import logging
import os
import re
import secrets
import sys
import threading
from dataclasses import dataclass
from typing import Any, Callable, Optional, Protocol

BRIDGE_PROTOCOL = 1
BRIDGE_VERSION = "0.1.0"
DEVICE_PROTOCOL = 1          # Component 3 USB protocol (firmware usb_protocol.cpp)
BAUD_RATE = 115200           # firmware Serial / Serial0 setting
MAX_FRAME_BYTES = 4096       # firmware C3_MAX_FRAME_BYTES, app MAX_FRAME_BYTES
MAX_CLIENT_MESSAGE_BYTES = 8192
MAX_CHUNK_BYTES = 2048
MAX_QUEUED_MESSAGES = 256
AUTH_TIMEOUT_S = 3.0
OPEN_RETRY_S = 1.0
READ_TIMEOUT_S = 0.2
DEFAULT_WS_PORT = 8765
LOOPBACK_HOST = "127.0.0.1"

ALLOWED_COMMANDS = frozenset({"hello", "get_status", "get_capabilities", "get_sensor_status", "test_connection", "set_time"})
PROVISIONING_COMMANDS = frozenset({"set_wifi", "set_server", "set_token", "exit_provisioning"})
REQUEST_ID = re.compile(r"^[A-Za-z0-9-]{8,40}$")

# Display hints only — the port is never chosen or trusted because of them.
KNOWN_USB_SERIAL_VIDS = {
    0x303A: "Espressif (native USB)",
    0x10C4: "Silicon Labs CP210x",
    0x1A86: "WCH CH34x",
    0x0403: "FTDI",
}

log = logging.getLogger("c3_usb_bridge")


# ---------------------------------------------------------------------------
# Serial access (pyserial behind a small interface, replaceable in tests)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PortInfo:
    device: str
    description: str
    vid: Optional[int]
    pid: Optional[int]
    manufacturer: Optional[str]

    @property
    def is_usb(self) -> bool:
        return self.vid is not None

    def label(self) -> str:
        ids = f" [USB {self.vid:04X}:{self.pid:04X}]" if self.vid is not None and self.pid is not None else " [not USB]"
        hint = KNOWN_USB_SERIAL_VIDS.get(self.vid or -1)
        return f"{self.device}: {self.description}{ids}" + (f" — {hint}" if hint else "")


class SerialHandle(Protocol):
    def read(self, size: int) -> bytes: ...
    def write(self, data: bytes) -> int: ...
    def close(self) -> None: ...
    @property
    def in_waiting(self) -> int: ...


class PortBusyError(Exception):
    """The COM port exists but another program holds it."""


class PortMissingError(Exception):
    """The COM port does not exist (unplugged or wrong name)."""


class SerialBackend(Protocol):
    def list_ports(self) -> list[PortInfo]: ...
    def open(self, device: str) -> SerialHandle: ...


class PySerialBackend:
    def list_ports(self) -> list[PortInfo]:
        from serial.tools import list_ports

        return [
            PortInfo(p.device, p.description or "", p.vid, p.pid, p.manufacturer)
            for p in sorted(list_ports.comports(), key=lambda port: port.device)
        ]

    def open(self, device: str) -> SerialHandle:
        import serial

        handle = serial.Serial()
        handle.port = device
        handle.baudrate = BAUD_RATE
        handle.timeout = READ_TIMEOUT_S
        handle.write_timeout = 1.0
        # DTR/RTS low (as the Android module does): no auto-reset into the
        # bootloader and GPIO0 is not held low on USB-UART boards.
        handle.dtr = False
        handle.rts = False
        try:
            handle.open()  # exclusive on Windows
        except serial.SerialException as exc:
            text = str(exc)
            if "PermissionError" in text or "Access is denied" in text:
                raise PortBusyError(device) from exc
            if "FileNotFoundError" in text or "cannot find" in text:
                raise PortMissingError(device) from exc
            raise
        return handle


# ---------------------------------------------------------------------------
# Client message validation
# ---------------------------------------------------------------------------


def validate_client_message(raw: Any, allow_provisioning: bool = False) -> tuple[Optional[str], Optional[str]]:
    """Returns (line_to_forward, None) or (None, error_code)."""
    if not isinstance(raw, str):
        return None, "binary_not_supported"
    if len(raw.encode("utf-8")) > MAX_CLIENT_MESSAGE_BYTES:
        return None, "message_too_large"
    try:
        message = json.loads(raw)
    except ValueError:
        return None, "malformed_message"
    if not isinstance(message, dict) or message.get("type") != "serial_write":
        return None, "unknown_message_type"
    line = message.get("line")
    if not isinstance(line, str) or "\n" in line or "\r" in line:
        return None, "invalid_line"
    if len(line.encode("utf-8")) + 1 > MAX_FRAME_BYTES:
        return None, "frame_too_large"
    try:
        frame = json.loads(line)
    except ValueError:
        return None, "malformed_frame"
    if not isinstance(frame, dict) or frame.get("protocol") != DEVICE_PROTOCOL:
        return None, "unsupported_protocol"
    command = frame.get("command")
    allowed = ALLOWED_COMMANDS | PROVISIONING_COMMANDS if allow_provisioning else ALLOWED_COMMANDS
    if command not in allowed:
        # Provisioning needs explicit consent at the laptop (--allow-provisioning).
        return None, "command_not_allowed"
    request_id = frame.get("request_id")
    if not isinstance(request_id, str) or not REQUEST_ID.fullmatch(request_id):
        return None, "invalid_request_id"
    return line, None


# ---------------------------------------------------------------------------
# Bridge
# ---------------------------------------------------------------------------


class SerialBridge:
    """One COM port, at most one authenticated WebSocket client."""

    def __init__(
        self,
        backend: SerialBackend,
        port_name: str,
        token: str,
        *,
        open_retry_s: float = OPEN_RETRY_S,
        allow_provisioning: bool = False,
    ) -> None:
        self.allow_provisioning = allow_provisioning
        self.backend = backend
        self.port_name = port_name
        self.token = token
        self.open_retry_s = open_retry_s
        self.port_state = "no_port"  # no_port | open | busy | error
        self.port_message: Optional[str] = None
        self.session = 0
        self.dropped_messages = 0
        self._handle: Optional[SerialHandle] = None
        self._reader: Optional[threading.Thread] = None
        self._stop_reader = threading.Event()
        self._write_lock = asyncio.Lock()
        self._client: Any = None
        self._outbox: Optional[asyncio.Queue[str]] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._stopping = False

    # -- serial side -------------------------------------------------------

    async def supervise(self) -> None:
        """Opens the port whenever it is present and not open."""
        self._loop = asyncio.get_running_loop()
        while not self._stopping:
            if self._handle is None:
                await self._try_open()
            await asyncio.sleep(self.open_retry_s)

    async def _try_open(self) -> None:
        present = any(port.device == self.port_name for port in await asyncio.to_thread(self.backend.list_ports))
        if not present:
            self._set_port_state("no_port", f"{self.port_name} is not present.")
            return
        try:
            handle = await asyncio.to_thread(self.backend.open, self.port_name)
        except PortBusyError:
            self._set_port_state("busy", f"{self.port_name} is in use by another program (close any serial monitor).")
            return
        except PortMissingError:
            self._set_port_state("no_port", f"{self.port_name} is not present.")
            return
        except Exception:  # noqa: BLE001 - reported, then retried
            self._set_port_state("error", f"{self.port_name} could not be opened.")
            return
        self._handle = handle
        self.session += 1
        self._stop_reader = threading.Event()
        self._reader = threading.Thread(target=self._read_loop, args=(handle, self.session, self._stop_reader), daemon=True)
        self._reader.start()
        self._set_port_state("open", None)

    def _read_loop(self, handle: SerialHandle, session: int, stop: threading.Event) -> None:
        loop = self._loop
        assert loop is not None
        while not stop.is_set():
            try:
                size = max(1, min(handle.in_waiting, MAX_CHUNK_BYTES))
                data = handle.read(size)
            except Exception:  # noqa: BLE001 - unplug / driver error
                if not stop.is_set():
                    loop.call_soon_threadsafe(self._serial_lost, session)
                return
            if data:
                loop.call_soon_threadsafe(self._serial_data, session, data)

    def _serial_data(self, session: int, data: bytes) -> None:
        if session != self.session or self._handle is None:
            return
        self._post({"type": "serial_data", "session": session, "data": base64.b64encode(data).decode("ascii")})

    def _serial_lost(self, session: int) -> None:
        if session != self.session or self._handle is None:
            return
        log.info("Serial connection on %s lost", self.port_name)
        self._close_handle()
        self._set_port_state("no_port", f"Lost the connection to {self.port_name}.")

    def _close_handle(self) -> None:
        self._stop_reader.set()
        handle, self._handle = self._handle, None
        if handle is not None:
            try:
                handle.close()
            except Exception:  # noqa: BLE001
                pass

    def _set_port_state(self, state: str, message: Optional[str]) -> None:
        if state == self.port_state and message == self.port_message:
            return
        self.port_state = state
        self.port_message = message
        log.info("Port %s: %s", self.port_name, state)
        self._post(self._port_status())

    def _port_status(self) -> dict[str, Any]:
        return {
            "type": "port_status",
            "state": self.port_state,
            "port": self.port_name,
            "session": self.session if self.port_state == "open" else None,
            "message": self.port_message,
        }

    async def write_line(self, line: str) -> bool:
        handle = self._handle
        if handle is None:
            return False
        async with self._write_lock:
            try:
                await asyncio.to_thread(handle.write, (line + "\n").encode("utf-8"))
                return True
            except Exception:  # noqa: BLE001
                self._serial_lost(self.session)
                return False

    # -- WebSocket side ------------------------------------------------------

    def _post(self, message: dict[str, Any]) -> None:
        if self._outbox is None:
            return
        try:
            self._outbox.put_nowait(json.dumps(message, separators=(",", ":")))
        except asyncio.QueueFull:
            self.dropped_messages += 1  # client too slow; reported below

    async def handle_client(self, websocket: Any) -> None:
        try:
            first = await asyncio.wait_for(websocket.recv(), AUTH_TIMEOUT_S)
        except (asyncio.TimeoutError, Exception):  # noqa: BLE001
            await websocket.close(4401, "authentication required")
            return
        if not self._authenticated(first):
            log.warning("Rejected a bridge client with an invalid token")
            await websocket.close(4401, "invalid token")
            return
        if self._client is not None:
            await websocket.close(4409, "another client is connected")
            return
        self._client = websocket
        self._outbox = asyncio.Queue(MAX_QUEUED_MESSAGES)
        log.info("Bridge client connected")
        sender = asyncio.create_task(self._send_loop(websocket, self._outbox))
        self._post({"type": "bridge_hello", "bridge_protocol": BRIDGE_PROTOCOL, "bridge_version": BRIDGE_VERSION, "allows_provisioning": self.allow_provisioning})
        self._post(self._port_status())
        try:
            async for raw in websocket:
                line, error = validate_client_message(raw, self.allow_provisioning)
                if error:
                    log.info("Refused a client message: %s", error)  # never the content
                    self._post({"type": "error", "error": error})
                elif not await self.write_line(line or ""):
                    self._post({"type": "error", "error": "port_not_open"})
        except Exception:  # noqa: BLE001 - client went away
            pass
        finally:
            sender.cancel()
            self._client = None
            self._outbox = None
            log.info("Bridge client disconnected")

    def _authenticated(self, raw: Any) -> bool:
        try:
            message = json.loads(raw) if isinstance(raw, str) and len(raw) <= 512 else None
        except ValueError:
            return False
        token = message.get("token") if isinstance(message, dict) and message.get("type") == "auth" else None
        return isinstance(token, str) and hmac.compare_digest(token.encode("utf-8"), self.token.encode("utf-8"))

    async def _send_loop(self, websocket: Any, outbox: asyncio.Queue[str]) -> None:
        reported = 0
        while True:
            message = await outbox.get()
            if self.dropped_messages != reported:
                reported = self.dropped_messages
                await websocket.send(json.dumps({"type": "error", "error": "messages_dropped", "count": reported}))
            await websocket.send(message)

    async def shutdown(self) -> None:
        self._stopping = True
        self._close_handle()
        if self._client is not None:
            await self._client.close(1001, "bridge stopped")


async def serve_bridge(
    bridge: SerialBridge,
    ws_port: int,
    started: Optional[Callable[[int], None]] = None,
) -> None:
    from websockets.asyncio.server import serve

    async with serve(
        bridge.handle_client,
        LOOPBACK_HOST,  # loopback only; never all interfaces
        ws_port,
        max_size=MAX_CLIENT_MESSAGE_BYTES,
        ping_interval=10,
        ping_timeout=10,
    ) as server:
        actual = server.sockets[0].getsockname()[1]
        if started:
            started(actual)
        supervisor = asyncio.create_task(bridge.supervise())
        try:
            await asyncio.Future()
        finally:
            supervisor.cancel()
            await bridge.shutdown()


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def choose_port(ports: list[PortInfo], requested: Optional[str]) -> Optional[str]:
    if requested:
        return requested
    usb = [port for port in ports if port.is_usb]
    return usb[0].device if len(usb) == 1 else None


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Component 3 Windows USB serial bridge (development only).")
    parser.add_argument("--list", action="store_true", help="list COM ports and exit")
    parser.add_argument("--port", help="COM port of the ESP32, e.g. COM5")
    parser.add_argument("--ws-port", type=int, default=DEFAULT_WS_PORT, help=f"loopback WebSocket port (default {DEFAULT_WS_PORT})")
    parser.add_argument("--allow-provisioning", action="store_true", help="also forward Wi-Fi setup commands (set_wifi, set_server, set_token, exit_provisioning)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    backend = PySerialBackend()
    ports = backend.list_ports()
    if args.list:
        print("\n".join(port.label() for port in ports) or "No COM ports found.")
        return 0
    port = choose_port(ports, args.port)
    if port is None:
        print("Choose the ESP32's COM port with --port. Available ports:")
        print("\n".join("  " + p.label() for p in ports) or "  (none)")
        return 2

    token = os.environ.get("C3_BRIDGE_TOKEN", "")
    if len(token) < 24:
        token = secrets.token_urlsafe(24)
        print("Session token (start Metro with it):")
        print(f'  $env:EXPO_PUBLIC_C3_BRIDGE_TOKEN = "{token}"')
    if args.allow_provisioning:
        print("Provisioning ENABLED: the app may send Wi-Fi settings and a device credential to the ESP32 through this bridge.")
    bridge = SerialBridge(backend, port, token, allow_provisioning=args.allow_provisioning)

    def started(actual: int) -> None:
        print(f"Bridge listening on ws://{LOOPBACK_HOST}:{actual} (emulator: ws://10.0.2.2:{actual}) for {port}. Ctrl+C to stop.")

    try:
        asyncio.run(serve_bridge(bridge, args.ws_port, started))
    except KeyboardInterrupt:
        pass
    except OSError as exc:
        print(f"Could not start the bridge: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
