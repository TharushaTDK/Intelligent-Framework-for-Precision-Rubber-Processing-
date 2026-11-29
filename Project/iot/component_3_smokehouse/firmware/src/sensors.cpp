#include "sensors.h"

#include <Wire.h>

// Supported layouts (see config.h):
//   two-bus: L1/L2 on bus 1 (0x44/0x45), L3 on bus 2 — no multiplexer;
//   mux:     all three on one bus behind a TCA9548A.
#if defined(C3_SENSOR_TOPOLOGY_TWO_BUS)
#define C3_SENSORS_WIRED 1
#define C3_USE_MUX 0
#if (C3_L1_BUS == C3_L2_BUS && C3_L1_ADDRESS == C3_L2_ADDRESS) || (C3_L1_BUS == C3_L3_BUS && C3_L1_ADDRESS == C3_L3_ADDRESS) || \
    (C3_L2_BUS == C3_L3_BUS && C3_L2_ADDRESS == C3_L3_ADDRESS)
#error "Two layers share the same I2C bus and address; give each SHT31 a unique bus/address pair."
#endif
#elif defined(C3_I2C_SDA_PIN) && defined(C3_I2C_SCL_PIN)
#define C3_SENSORS_WIRED 1
#define C3_USE_MUX 1
#if !defined(C3_TCA9548A_ADDRESS) || !defined(C3_L1_MUX_CHANNEL) || !defined(C3_L2_MUX_CHANNEL) || \
    !defined(C3_L3_MUX_CHANNEL) || !defined(C3_SHT31_ADDRESS)
#error "Three SHT31 sensors on one bus need a TCA9548A multiplexer: define C3_TCA9548A_ADDRESS, C3_Ln_MUX_CHANNEL and C3_SHT31_ADDRESS."
#endif
#else
#define C3_SENSORS_WIRED 0
#define C3_USE_MUX 0
#endif

namespace {
SemaphoreHandle_t mutex = nullptr;
volatile bool busOk = false;

SensorSample result(uint8_t status) { return SensorSample{status, NAN, NAN}; }

#if C3_SENSORS_WIRED
TwoWire bus2(1);  // second I2C controller of the ESP32-S3

uint8_t crc8(const uint8_t *data, size_t length) {
  uint8_t crc = 0xFF;
  for (size_t i = 0; i < length; ++i) {
    crc ^= data[i];
    for (int bit = 0; bit < 8; ++bit) crc = (crc & 0x80) ? (crc << 1) ^ 0x31 : (crc << 1);
  }
  return crc;
}

// Single-shot, high repeatability, no clock stretching (datasheet 0x2400).
SensorSample readSht31(TwoWire &bus, uint8_t address) {
  bus.beginTransmission(address);
  bus.write(0x24);
  bus.write(0x00);
  if (bus.endTransmission() != 0) return result(SENSOR_NOT_PRESENT);
  delay(16);
  uint8_t raw[6];
  if (bus.requestFrom(address, static_cast<uint8_t>(6)) != 6) return result(SENSOR_READ_ERROR);
  for (uint8_t &byte : raw) byte = bus.read();
  if (crc8(raw, 2) != raw[2] || crc8(raw + 3, 2) != raw[5]) return result(SENSOR_READ_ERROR);
  float temperature = -45.0f + 175.0f * ((raw[0] << 8) | raw[1]) / 65535.0f;
  float humidity = 100.0f * ((raw[3] << 8) | raw[4]) / 65535.0f;
  // Sensor's specified operating range; outside it no value is reported.
  if (temperature < -40.0f || temperature > 125.0f || humidity < 0.0f || humidity > 100.0f) return result(SENSOR_OUT_OF_RANGE);
  return SensorSample{SENSOR_OK, temperature, humidity};
}

#if C3_USE_MUX
const uint8_t kChannels[3] = {C3_L1_MUX_CHANNEL, C3_L2_MUX_CHANNEL, C3_L3_MUX_CHANNEL};

SensorSample readLayer(uint8_t layer) {
  Wire.beginTransmission(C3_TCA9548A_ADDRESS);
  Wire.write(static_cast<uint8_t>(1U << kChannels[layer]));
  if (Wire.endTransmission() != 0) {
    busOk = false;
    return result(SENSOR_READ_ERROR);
  }
  busOk = true;
  return readSht31(Wire, C3_SHT31_ADDRESS);
}
#else
const uint8_t kBuses[3] = {C3_L1_BUS, C3_L2_BUS, C3_L3_BUS};
const uint8_t kAddresses[3] = {C3_L1_ADDRESS, C3_L2_ADDRESS, C3_L3_ADDRESS};

SensorSample readLayer(uint8_t layer) {
  SensorSample sample = readSht31(kBuses[layer] == 2 ? bus2 : Wire, kAddresses[layer]);
  // The buses are "ok" once any sensor has answered on them.
  if (sample.status == SENSOR_OK) busOk = true;
  return sample;
}
#endif
#endif
}  // namespace

void sensorsBegin() {
  mutex = xSemaphoreCreateMutex();
#if C3_SENSORS_WIRED && C3_USE_MUX
  Wire.begin(C3_I2C_SDA_PIN, C3_I2C_SCL_PIN, 100000);
#elif C3_SENSORS_WIRED
  Wire.begin(C3_BUS1_SDA_PIN, C3_BUS1_SCL_PIN, 100000);
  bus2.begin(C3_BUS2_SDA_PIN, C3_BUS2_SCL_PIN, 100000);
#endif
}

bool sensorsConfigured() { return C3_SENSORS_WIRED != 0; }

const char *sensorsBusState() {
  if (!sensorsConfigured()) return "not_configured";
  return busOk ? "ok" : "error";
}

SensorSample sensorsRead(uint8_t layerIndex) {
  if (!sensorsConfigured() || layerIndex > 2) return result(SENSOR_NOT_CONFIGURED);
#if C3_SENSORS_WIRED
  xSemaphoreTake(mutex, portMAX_DELAY);
  SensorSample sample = readLayer(layerIndex);
  xSemaphoreGive(mutex);
  return sample;
#else
  return result(SENSOR_NOT_CONFIGURED);
#endif
}
