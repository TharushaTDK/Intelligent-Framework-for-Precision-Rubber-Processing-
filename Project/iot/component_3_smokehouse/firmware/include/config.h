#pragma once
// Component 3 firmware configuration. Contains NO secrets: Wi-Fi, server
// and device credentials are written over USB during provisioning and
// kept in NVS.

#define C3_FIRMWARE_VERSION "0.1.0"
#define C3_BOARD_NAME "esp32-s3-devkitc-1"
#define C3_DEVICE_TYPE "component3_smokehouse"
#define C3_PROTOCOL_VERSION 1
#define C3_MAX_FRAME_BYTES 4096

// Provisioning window: opened by pressing the BOOT button once after the
// board has started (ESP32-S3-DevKitC-1: BOOT is GPIO0, active low), or
// automatically for 10 minutes after boot while nothing is configured.
#define C3_PROVISION_BUTTON_PIN 0
#define C3_PROVISION_WINDOW_S 600

// ---------------------------------------------------------------------------
// Sensor wiring — three SHT31 sensors directly on the ESP32-S3, no
// multiplexer (layout agreed with the project owner, 2026-11-29). An SHT31
// has only two addresses, so the third sensor uses the second I2C bus:
//
//   L1 (lower)  bus 1  SDA GPIO 8, SCL GPIO 9   ADDR -> GND   = 0x44
//   L2 (middle) bus 1  SDA GPIO 8, SCL GPIO 9   ADDR -> 3.3 V = 0x45
//   L3 (upper)  bus 2  SDA GPIO 4, SCL GPIO 5   ADDR -> GND   = 0x44
//
// All sensors on 3.3 V. Change the numbers below if you wire differently
// (avoid GPIO 0, 3, 19, 20, 26-32, 35-37, 45, 46 on this board). A layer
// that does not answer is reported as not_present — never a value.
#define C3_SENSOR_TOPOLOGY_TWO_BUS 1
#define C3_BUS1_SDA_PIN 8
#define C3_BUS1_SCL_PIN 9
#define C3_BUS2_SDA_PIN 4
#define C3_BUS2_SCL_PIN 5
#define C3_L1_BUS 1
#define C3_L1_ADDRESS 0x44
#define C3_L2_BUS 1
#define C3_L2_ADDRESS 0x45
#define C3_L3_BUS 2
#define C3_L3_ADDRESS 0x44
//
// Alternative: one bus through a TCA9548A multiplexer. Remove the block
// above and define C3_I2C_SDA_PIN, C3_I2C_SCL_PIN, C3_TCA9548A_ADDRESS,
// C3_L1_MUX_CHANNEL, C3_L2_MUX_CHANNEL, C3_L3_MUX_CHANNEL, C3_SHT31_ADDRESS.
// ---------------------------------------------------------------------------

// Telemetry (backend limits: sent_at within +5/-15 min; recorded_at no
// older than 24 h when received).
#define C3_SAMPLE_INTERVAL_S 600
#define C3_OUTBOX_CAPACITY 144
#define C3_OUTBOX_EXPIRY_S (24UL * 3600UL - 600UL)
#define C3_TELEMETRY_PATH "/api/v1/smokehouse/device/telemetry"
#define C3_DEVICE_SELF_PATH "/api/v1/smokehouse/device/self"
