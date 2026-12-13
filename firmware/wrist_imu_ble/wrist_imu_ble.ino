// Tennis wrist (or upper-back) unit: Seeed XIAO nRF52840 Sense, on-board LSM6DS3TR-C IMU, BLE notify.
// Sends 20-byte packets that connectors/protocols.parse_imu decodes:
//   uint32 t_ms | int16 ax ay az (mg) | int16 gx gy gz (0.1 deg/s) | uint16 seq      (little endian)
// STARTING POINT, NOT YET TESTED ON HARDWARE.
//
// Board package: "Seeed nRF52 mbed-enabled Boards" (needed for ArduinoBLE). Libraries: ArduinoBLE,
// "Seeed Arduino LSM6DS3". The on-board IMU saturates at 16 g; ball impacts can exceed that, which is why the
// budget adds an LSM6DSO32 (32 g) breakout on I2C for impact peaks. Add it with the Adafruit LSM6DS library.
// Note: int16 gyro in 0.1 deg/s covers +-3276 deg/s; set the gyro to 2000 dps.

#include <ArduinoBLE.h>
#include <LSM6DS3.h>
#include <Wire.h>

#define RATE_HZ 200
LSM6DS3 imu(I2C_MODE, 0x6A);
BLEService imuService("6e400001-b5a3-f393-e0a9-e50e24dcca9e");
BLECharacteristic imuChar("6e400003-b5a3-f393-e0a9-e50e24dcca9e", BLENotify, 20);
uint16_t seq = 0;
uint32_t nextSample = 0;

static void put16(uint8_t *b, int i, int16_t v) { b[i] = v & 0xFF; b[i + 1] = (v >> 8) & 0xFF; }

void setup() {
  imu.settings.accelRange = 16;     // g
  imu.settings.gyroRange = 2000;    // deg/s
  imu.settings.accelSampleRate = 416;
  imu.settings.gyroSampleRate = 416;
  imu.begin();
  BLE.begin();
  BLE.setLocalName("TI-WRIST");
  BLE.setAdvertisedService(imuService);
  imuService.addCharacteristic(imuChar);
  BLE.addService(imuService);
  BLE.setConnectionInterval(6, 12);  // 7.5-15 ms, enough for 200 packets per second
  BLE.advertise();
}

void loop() {
  BLEDevice central = BLE.central();
  if (!central || !central.connected()) { BLE.poll(); return; }
  uint32_t now = millis();
  if (now < nextSample) { BLE.poll(); return; }
  nextSample = now + 1000 / RATE_HZ;
  uint8_t b[20];
  b[0] = now & 0xFF; b[1] = (now >> 8) & 0xFF; b[2] = (now >> 16) & 0xFF; b[3] = (now >> 24) & 0xFF;
  put16(b, 4, (int16_t)(imu.readFloatAccelX() * 1000));
  put16(b, 6, (int16_t)(imu.readFloatAccelY() * 1000));
  put16(b, 8, (int16_t)(imu.readFloatAccelZ() * 1000));
  put16(b, 10, (int16_t)(imu.readFloatGyroX() * 10));
  put16(b, 12, (int16_t)(imu.readFloatGyroY() * 10));
  put16(b, 14, (int16_t)(imu.readFloatGyroZ() * 10));
  b[16] = seq & 0xFF; b[17] = (seq >> 8) & 0xFF;
  b[18] = 0; b[19] = 0;  // padding to 20 bytes
  seq++;
  imuChar.writeValue(b, 20);
}
