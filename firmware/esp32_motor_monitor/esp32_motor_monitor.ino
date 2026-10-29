/* MOTORGUARD AI ESP32 starter firmware
 * Libraries: Adafruit ADXL345, Adafruit Unified Sensor, Adafruit INA219, ArduinoJson.
 * Set Wi-Fi, API_BASE, pins, sensor calibration and pulses/revolution to your setup.
 * Safety: validate motor stall current, driver ratings, fuse, wiring and sensor voltage limits.
 */
#include <WiFi.h>
#include <HTTPClient.h>
#include <Wire.h>
#include <Adafruit_Sensor.h>
#include <Adafruit_ADXL345_U.h>
#include <Adafruit_INA219.h>
#include <ArduinoJson.h>

const char* WIFI_SSID = "YOUR_WIFI_NAME";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
// Replace with your computer's LAN IPv4 address; do not use localhost from the ESP32.
const char* API_BASE = "http://192.168.1.100:8000/api/v1/sensors/readings";
const char* DEVICE_ID = "motor-esp32-01";
const int HALL_PIN = 27;
const float PULSES_PER_REV = 1.0f;  // one magnet pulse per revolution; change for your setup
const unsigned long WINDOW_MS = 1000;
const unsigned long SEND_EVERY_MS = 2000;

Adafruit_ADXL345_Unified accel = Adafruit_ADXL345_Unified(12345);
Adafruit_INA219 ina219;
volatile uint32_t hallPulses = 0;
unsigned long lastSend = 0;
bool accelReady = false, inaReady = false;

void IRAM_ATTR onHallPulse() { hallPulses++; }

void connectWiFi() {
  if (WiFi.status() == WL_CONNECTED) return;
  WiFi.mode(WIFI_STA); WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  unsigned long start = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - start < 15000) delay(250);
}

void setup() {
  Serial.begin(115200); delay(300);
  Wire.begin();
  pinMode(HALL_PIN, INPUT_PULLUP);
  attachInterrupt(digitalPinToInterrupt(HALL_PIN), onHallPulse, FALLING);
  accelReady = accel.begin();
  if (accelReady) accel.setRange(ADXL345_RANGE_4_G);
  inaReady = ina219.begin();
  connectWiFi();
  Serial.printf("ADXL345=%s INA219=%s WiFi=%s\n", accelReady?"OK":"MISSING", inaReady?"OK":"MISSING", WiFi.status()==WL_CONNECTED?"OK":"OFFLINE");
}

void loop() {
  if (millis() - lastSend < SEND_EVERY_MS) { delay(10); return; }
  lastSend = millis();
  connectWiFi();
  if (WiFi.status() != WL_CONNECTED) { Serial.println("WiFi offline; skipping sample"); return; }
  if (!accelReady || !inaReady) { Serial.println("Sensor missing; refusing to fabricate a full reading"); return; }

  // Gather a basic acceleration window. This is a starter low-rate feature, not a validated FFT pipeline.
  const int N = 40; const unsigned long intervalUs = 25000;
  float sx=0,sy=0,sz=0, sx2=0,sy2=0,sz2=0, peak=0;
  float xs[N],ys[N],zs[N];
  for (int i=0;i<N;i++) {
    sensors_event_t event; accel.getEvent(&event);
    xs[i]=event.acceleration.x/9.80665f; ys[i]=event.acceleration.y/9.80665f; zs[i]=event.acceleration.z/9.80665f;
    sx+=xs[i]; sy+=ys[i]; sz+=zs[i]; delayMicroseconds(intervalUs);
  }
  float mx=sx/N,my=sy/N,mz=sz/N;
  for (int i=0;i<N;i++) {
    float x=xs[i]-mx,y=ys[i]-my,z=zs[i]-mz;
    sx2+=x*x; sy2+=y*y; sz2+=z*z;
    float mag=sqrtf(x*x+y*y+z*z); if(mag>peak) peak=mag;
  }
  float axRms=sqrtf(sx2/N), ayRms=sqrtf(sy2/N), azRms=sqrtf(sz2/N);
  float vibRms=sqrtf((sx2+sy2+sz2)/N);
  float crest=vibRms>0.0001f?peak/vibRms:0;
  float voltage=ina219.getBusVoltage_V();
  float current=ina219.getCurrent_mA()/1000.0f;
  if (!isfinite(voltage)||!isfinite(current)||voltage<0||current<0) { Serial.println("Invalid INA219 reading; skipped"); return; }

  noInterrupts(); uint32_t pulses=hallPulses; hallPulses=0; interrupts();
  // Pulse frequency over the send interval. This is a short-window estimate; use a longer window for slow motors.
  float rpm=(pulses*60000.0f)/(float)SEND_EVERY_MS/PULSES_PER_REV;
  StaticJsonDocument<1024> doc;
  doc["device_id"]=DEVICE_ID; doc["source"]="esp32";
  doc["vibration_rms"]=vibRms; doc["peak_vibration"]=peak; doc["crest_factor"]=crest;
  // This starter does not calculate a calibrated dominant frequency; null lets backend median-impute it.
  doc["dominant_frequency_hz"]=nullptr;
  doc["rpm"]=rpm; doc["voltage_v"]=voltage; doc["current_a"]=current; doc["power_w"]=voltage*current;
  doc["rpm_variability_pct"]=nullptr; doc["accel_x_rms"]=axRms; doc["accel_y_rms"]=ayRms; doc["accel_z_rms"]=azRms;
  doc["sample_rate_hz"]=40.0; doc["window_seconds"]=1.0;
  String body; serializeJson(doc,body);
  HTTPClient http; http.setTimeout(3500); http.begin(API_BASE); http.addHeader("Content-Type","application/json");
  int status=http.POST(body); Serial.printf("POST status=%d body=%s\n",status,body.c_str()); http.end();
}
