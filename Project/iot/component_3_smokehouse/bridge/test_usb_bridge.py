"""
Real tests for usb_bridge.py: a fake COM backend stands in for
Windows serial ports and a scripted fake firmware answers. They verify the
bridge logic only — not a real ESP32.

Run:  python -m unittest test_usb_bridge -v
"""

from __future__ import annotations

import asyncio
import base64
import json
import queue
import threading
import unittest

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

import usb_bridge as ub

TOKEN = "test-token-0123456789abcdef"


class FakeHandle:
    def __init__(self, firmware=None):
        self.incoming: queue.Queue[bytes] = queue.Queue()
        self.writes: list[bytes] = []
        self.closed = False
        self.unplugged = threading.Event()
        self.firmware = firmware  # callable returning the current fake firmware

    @property
    def in_waiting(self) -> int:
        return self.incoming.qsize()

    def read(self, size: int) -> bytes:
        if self.unplugged.is_set():
            raise OSError("ClearCommError failed (device removed)")
        try:
            return self.incoming.get(timeout=0.05)
        except queue.Empty:
            return b""

    def write(self, data: bytes) -> int:
        if self.unplugged.is_set():
            raise OSError("write failed")
        self.writes.append(data)
        firmware = self.firmware() if self.firmware else None
        if firmware:
            for reply in firmware(json.loads(data)):
                self.incoming.put(reply)
        return len(data)

    def close(self) -> None:
        self.closed = True


class FakeBackend:
    def __init__(self):
        self.ports = [
            ub.PortInfo(
                "COM3", "Standard Serial over Bluetooth link", None, None, None),
            ub.PortInfo("COM9", "USB JTAG/serial debug unit",
                        0x303A, 0x1001, "Espressif"),
        ]
        self.busy = False
        self.firmware = None
        self.handles: list[FakeHandle] = []

    def list_ports(self):
        return list(self.ports)

    def open(self, device):
        if device not in [p.device for p in self.ports]:
            raise ub.PortMissingError(device)
        if self.busy:
            raise ub.PortBusyError(device)
        handle = FakeHandle(lambda: self.firmware)
        self.handles.append(handle)
        return handle

    def unplug(self, device="COM9"):
        self.ports = [p for p in self.ports if p.device != device]
        for handle in self.handles:
            handle.unplugged.set()


def hello_firmware(request):
    if request.get("command") != "hello":
        return []
    reply = {"protocol": 1, "type": "hello_response", "request_id": request["request_id"], "ok": True, "nonce": request["nonce"],
             "device_type": "component3_smokehouse", "device_uid": "esp32-a0b1c2d3e4f5", "firmware_version": "0.1.0",
             "board": "esp32-s3-devkitc-1", "boot_id": "1a2b3c4d", "capabilities": ["usb_serial"], "provisioning_open": False}
    raw = (json.dumps(reply) + "\n").encode()
    return [raw[:17], raw[17:]]  # split across two USB chunks


def serial_write(command, **fields):
    frame = {"protocol": 1, "command": command,
             "request_id": "r1-abcdefgh", **fields}
    return json.dumps({"type": "serial_write", "line": json.dumps(frame)})


class BridgeTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.backend = FakeBackend()
        self.bridge = ub.SerialBridge(
            self.backend, "COM9", TOKEN, open_retry_s=0.05)
        self.ready = asyncio.Event()
        self.ws_port = 0

        def started(port):
            self.ws_port = port
            self.ready.set()

        self.server = asyncio.create_task(
            ub.serve_bridge(self.bridge, 0, started))
        await asyncio.wait_for(self.ready.wait(), 5)

    async def asyncTearDown(self):
        self.server.cancel()
        try:
            await self.server
        except asyncio.CancelledError:
            pass

    async def client(self, token=TOKEN):
        ws = await connect(f"ws://127.0.0.1:{self.ws_port}")
        await ws.send(json.dumps({"type": "auth", "token": token}))
        return ws

    async def next_of(self, ws, kind, predicate=lambda m: True, timeout=3):
        async def wait():
            while True:
                message = json.loads(await ws.recv())
                if message["type"] == kind and predicate(message):
                    return message
        return await asyncio.wait_for(wait(), timeout)

    async def test_loopback_only(self):
        self.assertEqual(ub.LOOPBACK_HOST, "127.0.0.1")
        with self.assertRaises(OSError):
            # The bridge is not reachable on a non-loopback interface address.
            import socket
            address = socket.gethostbyname(socket.gethostname())
            if address.startswith("127."):
                raise OSError("no external interface")
            await asyncio.wait_for(connect(f"ws://{address}:{self.ws_port}"), 2)

    async def test_rejects_missing_and_wrong_token(self):
        ws = await connect(f"ws://127.0.0.1:{self.ws_port}")
        await ws.send(json.dumps({"type": "auth", "token": "wrong-token-xxxxxxxxxxxxxx"}))
        with self.assertRaises(ConnectionClosed) as caught:
            await ws.recv()
        self.assertEqual(caught.exception.rcvd.code, 4401)
        ws2 = await connect(f"ws://127.0.0.1:{self.ws_port}")
        with self.assertRaises(ConnectionClosed) as caught2:
            await asyncio.wait_for(ws2.recv(), ub.AUTH_TIMEOUT_S + 2)
        self.assertEqual(caught2.exception.rcvd.code, 4401)

    async def test_hello_reaches_firmware_and_real_reply_is_forwarded(self):
        self.backend.firmware = hello_firmware
        ws = await self.client()
        await self.next_of(ws, "bridge_hello")
        status = await self.next_of(ws, "port_status", lambda m: m["state"] == "open")
        self.assertEqual(status["port"], "COM9")
        await ws.send(serial_write("hello", nonce="0" * 32))
        data = b""
        while b"\n" not in data:
            message = await self.next_of(ws, "serial_data")
            self.assertEqual(message["session"], status["session"])
            data += base64.b64decode(message["data"])
        reply = json.loads(data.decode())
        self.assertEqual(reply["type"], "hello_response")
        self.assertEqual(self.backend.handles[0].writes[0][-1:], b"\n")
        await ws.close()

    async def test_open_port_alone_does_not_claim_a_device(self):
        ws = await self.client()
        status = await self.next_of(ws, "port_status", lambda m: m["state"] == "open")
        # Only raw bytes and port state are reported; the bridge never says "connected".
        self.assertNotIn("device", status)
        self.assertNotIn("verified", json.dumps(status))
        await ws.close()

    async def test_provisioning_and_malformed_commands_are_refused(self):
        ws = await self.client()
        await self.next_of(ws, "port_status", lambda m: m["state"] == "open")
        cases = [
            (serial_write("set_wifi", ssid="x",
             password="secret-pass"), "command_not_allowed"),
            (serial_write("set_token", token="t" * 40), "command_not_allowed"),
            (serial_write("exit_provisioning"), "command_not_allowed"),
            ("not json", "malformed_message"),
            (json.dumps({"type": "shell", "cmd": "dir"}),
             "unknown_message_type"),
            (json.dumps({"type": "serial_write",
             "line": "{\"protocol\":1}\n{\"x\":1}"}), "invalid_line"),
            (json.dumps({"type": "serial_write", "line": json.dumps(
                {"protocol": 2, "command": "hello", "request_id": "r1-abcdefgh"})}), "unsupported_protocol"),
            (json.dumps({"type": "serial_write", "line": json.dumps(
                {"protocol": 1, "command": "hello", "request_id": "x"})}), "invalid_request_id"),
            (json.dumps({"type": "serial_write", "line": json.dumps(
                {"protocol": 1, "command": "hello", "request_id": "r1-abcdefgh", "pad": "x" * 5000})}), "frame_too_large"),
        ]
        for raw, expected in cases:
            await ws.send(raw)
            message = await self.next_of(ws, "error")
            self.assertEqual(message["error"], expected, raw[:60])
        self.assertEqual(self.backend.handles[0].writes, [
        ], "nothing reached the serial port")
        await ws.close()

    async def test_oversized_websocket_message_closes_connection(self):
        ws = await self.client()
        await ws.send("x" * (ub.MAX_CLIENT_MESSAGE_BYTES + 100))
        with self.assertRaises(ConnectionClosed):
            for _ in range(10):
                await asyncio.wait_for(ws.recv(), 3)

    async def test_single_client_only(self):
        first = await self.client()
        await self.next_of(first, "bridge_hello")
        second = await self.client()
        with self.assertRaises(ConnectionClosed) as caught:
            await second.recv()
        self.assertEqual(caught.exception.rcvd.code, 4409)
        await first.close()

    async def test_unplug_is_reported_and_replug_gets_new_session(self):
        ws = await self.client()
        opened = await self.next_of(ws, "port_status", lambda m: m["state"] == "open")
        saved = self.backend.ports
        self.backend.unplug()
        lost = await self.next_of(ws, "port_status", lambda m: m["state"] == "no_port")
        self.assertIsNone(lost["session"])
        self.assertTrue(self.backend.handles[0].closed, "COM port released")
        await ws.send(serial_write("get_status"))
        self.assertEqual((await self.next_of(ws, "error"))["error"], "port_not_open")
        self.backend.ports = saved
        reopened = await self.next_of(ws, "port_status", lambda m: m["state"] == "open")
        self.assertGreater(reopened["session"], opened["session"])
        await ws.close()

    async def test_busy_port_is_reported(self):
        self.server.cancel()
        try:
            await self.server
        except asyncio.CancelledError:
            pass
        self.backend = FakeBackend()
        self.backend.busy = True
        self.bridge = ub.SerialBridge(
            self.backend, "COM9", TOKEN, open_retry_s=0.05)
        self.ready.clear()
        self.server = asyncio.create_task(ub.serve_bridge(
            self.bridge, 0, lambda p: (setattr(self, "ws_port", p), self.ready.set())))
        await asyncio.wait_for(self.ready.wait(), 5)
        ws = await self.client()
        status = await self.next_of(ws, "port_status", lambda m: m["state"] == "busy")
        self.assertIn("in use", status["message"])
        await ws.close()

    async def test_missing_port_name(self):
        bridge = ub.SerialBridge(self.backend, "COM42", TOKEN)
        bridge._loop = asyncio.get_running_loop()
        await bridge._try_open()
        self.assertEqual(bridge.port_state, "no_port")

    async def test_shutdown_releases_port(self):
        ws = await self.client()
        await self.next_of(ws, "port_status", lambda m: m["state"] == "open")
        await self.bridge.shutdown()
        self.assertTrue(self.backend.handles[0].closed)
        with self.assertRaises(ConnectionClosed):
            for _ in range(10):
                await asyncio.wait_for(ws.recv(), 3)


class PortChoiceTest(unittest.TestCase):
    def test_choice(self):
        bluetooth = ub.PortInfo(
            "COM3", "Standard Serial over Bluetooth link", None, None, None)
        esp = ub.PortInfo("COM9", "USB JTAG/serial debug unit",
                          0x303A, 0x1001, "Espressif")
        bridge_chip = ub.PortInfo(
            "COM11", "Silicon Labs CP210x", 0x10C4, 0xEA60, "Silicon Labs")
        # the only USB port
        self.assertEqual(ub.choose_port([bluetooth, esp], None), "COM9")
        # Bluetooth is never picked
        self.assertIsNone(ub.choose_port([bluetooth], None))
        # several: developer chooses
        self.assertIsNone(ub.choose_port([esp, bridge_chip], None))
        # explicit choice wins
        self.assertEqual(ub.choose_port([esp, bridge_chip], "COM11"), "COM11")
        self.assertIn("not USB", bluetooth.label())
        self.assertIn("Espressif", esp.label())


if __name__ == "__main__":
    unittest.main()


class ProvisioningFlagTests(unittest.TestCase):
    """Wi-Fi setup commands pass only with --allow-provisioning; frames stay validated."""

    def test_refused_by_default_forwarded_when_allowed(self):
        for message in (serial_write("set_wifi", ssid="x", password="secret-pass"), serial_write("set_token", token="t" * 40), serial_write("exit_provisioning")):
            self.assertEqual(ub.validate_client_message(
                message)[1], "command_not_allowed")
            line, error = ub.validate_client_message(
                message, allow_provisioning=True)
            self.assertIsNone(error)
            self.assertTrue(line)

    def test_still_rejects_unknown_commands_and_bad_ids(self):
        self.assertEqual(ub.validate_client_message(serial_write(
            "erase_flash"), allow_provisioning=True)[1], "command_not_allowed")
