/*
 ============================================================
  UAV TAG FIRMWARE — ESP32 WROOM DevKit  (v2: 3D tracking)
 ============================================================
  Role   : The "UAV" that moves around the room
  Does   : 1) Broadcasts BLE beacon (anchors measure its RSSI)
           2) Polls Python server for ML-corrected 3D position
           3) Shows live X / Y / Z + mode on OLED display

  OLED Wiring (unchanged from v1):
    OLED VCC  →  ESP32 3.3V  (pin labeled 3V3)
    OLED GND  →  ESP32 GND
    OLED SDA  →  ESP32 GPIO 21
    OLED SCL  →  ESP32 GPIO 22

  Libraries needed (Arduino IDE → Tools → Manage Libraries):
    1. "Adafruit SSD1306"     by Adafruit
    2. "Adafruit GFX Library" by Adafruit
    3. "ArduinoJson"          by Benoit Blanchon

  CHANGE vs v1:
    • /position response now includes "z" field
    • OLED shows X, Y, Z all on screen
 ============================================================
*/

#include <BLEDevice.h>
#include <BLEAdvertising.h>
#include <WiFi.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>

// ── CONFIG — change these to match your network ──────────
const char* WIFI_SSID     = "YOUR_WIFI_NAME";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
const char* SERVER_IP     = "192.168.X.X";   // your laptop IP
const int   SERVER_PORT   = 5000;
// ─────────────────────────────────────────────────────────

#define BLE_DEVICE_NAME  "UAV_TAG_5G"
#define OLED_WIDTH        128
#define OLED_HEIGHT        64
#define OLED_RESET         -1

Adafruit_SSD1306 display(OLED_WIDTH, OLED_HEIGHT, &Wire, OLED_RESET);
BLEAdvertising*  pAdvertising;

float pos_x = 0, pos_y = 0, pos_z = 0;
String mode_str   = "INIT";
int    pkt_count  = 0;
unsigned long last_poll = 0;

// ── OLED ─────────────────────────────────────────────────
void updateOLED(float x, float y, float z, String mode, int anchors) {
  display.clearDisplay();

  // Header bar
  display.fillRect(0, 0, 128, 13, WHITE);
  display.setTextColor(BLACK);
  display.setTextSize(1);
  display.setCursor(4, 3);
  display.print("5G PRS UAV 3D");

  display.setTextColor(WHITE);

  // X
  display.setCursor(0, 16);
  display.print("X:");
  display.print(x, 2);
  display.print("m");

  // Y
  display.setCursor(0, 26);
  display.print("Y:");
  display.print(y, 2);
  display.print("m");

  // Z  ← new
  display.setCursor(0, 36);
  display.print("Z:");
  display.print(z, 2);
  display.print("m");

  // Mode
  display.setCursor(0, 48);
  display.print("Mode:");
  display.print(mode);

  // Packet counter + anchor count
  display.setCursor(0, 57);
  display.print("A:");
  display.print(anchors);
  display.print(" P:");
  display.print(pkt_count % 1000);

  display.display();
}

void showBootScreen() {
  display.clearDisplay();
  display.setTextColor(WHITE);
  display.setTextSize(1);
  display.setCursor(10, 4);
  display.print("UAV 5G TRACKER");
  display.setCursor(10, 16);
  display.print("3D Positioning");
  display.drawRect(0, 0, 128, 64, WHITE);
  display.setCursor(5, 34);
  display.print("Connecting WiFi...");
  display.display();
}

// ── FETCH POSITION FROM SERVER ───────────────────────────
void fetchPosition() {
  if (WiFi.status() != WL_CONNECTED) return;
  if (millis() - last_poll < 800) return;
  last_poll = millis();

  HTTPClient http;
  String url = "http://" + String(SERVER_IP) + ":" +
               String(SERVER_PORT) + "/position";
  http.begin(url);
  int code = http.GET();

  if (code == 200) {
    String payload = http.getString();
    StaticJsonDocument<256> doc;
    if (!deserializeJson(doc, payload)) {
      pos_x    = doc["x"]    | 0.0f;
      pos_y    = doc["y"]    | 0.0f;
      pos_z    = doc["z"]    | 0.0f;   // ← new Z field
      mode_str = doc["mode"] | "NLOS";
      int anchors = doc["anchors"] | 0;
      updateOLED(pos_x, pos_y, pos_z, mode_str, anchors);
    }
  }
  http.end();
}

// ── SETUP ─────────────────────────────────────────────────
void setup() {
  Serial.begin(115200);

  // OLED
  Wire.begin(21, 22);
  if (!display.begin(SSD1306_SWITCHCAPVCC, 0x3C)) {
    Serial.println("OLED not found — check wiring");
    while (true);
  }
  showBootScreen();

  // WiFi
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  int tries = 0;
  while (WiFi.status() != WL_CONNECTED && tries < 20) {
    delay(500); tries++;
    Serial.print(".");
  }
  Serial.println("\nWiFi IP: " + WiFi.localIP().toString());

  // BLE broadcast
  BLEDevice::init(BLE_DEVICE_NAME);
  pAdvertising = BLEDevice::getAdvertising();
  BLEAdvertisementData advData;
  advData.setName(BLE_DEVICE_NAME);
  advData.setFlags(0x06);
  pAdvertising->setAdvertisementData(advData);
  pAdvertising->setMinInterval(100);
  pAdvertising->setMaxInterval(150);
  pAdvertising->start();
  Serial.println("BLE broadcasting as: " + String(BLE_DEVICE_NAME));
}

// ── LOOP ──────────────────────────────────────────────────
void loop() {
  pkt_count++;
  fetchPosition();
  delay(50);
}
