/*
 ============================================================
  UAV TAG FIRMWARE  —  ESP32 WROOM DevKit
 ============================================================
  Role   : The "UAV" that moves around the room
  Does   : 1) Broadcasts BLE beacon (anchors measure its RSSI)
           2) Polls Python server for corrected position
           3) Shows live position + RSSI on OLED display

  OLED Wiring (do this before uploading):
    OLED VCC  →  ESP32 3.3V  (pin labeled 3V3)
    OLED GND  →  ESP32 GND
    OLED SDA  →  ESP32 GPIO 21
    OLED SCL  →  ESP32 GPIO 22

  Libraries needed (install via Arduino IDE → Tools → Manage Libraries):
    1. "Adafruit SSD1306"  by Adafruit
    2. "Adafruit GFX Library" by Adafruit
    3. "ArduinoJson" by Benoit Blanchon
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
const char* WIFI_SSID     = "YOUR_WIFI_NAME";       // your phone hotspot or router
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
const char* SERVER_IP     = "192.168.X.X";          // your laptop IP (run ipconfig/ifconfig)
const int   SERVER_PORT   = 5000;
// ─────────────────────────────────────────────────────────

#define BLE_DEVICE_NAME   "UAV_TAG_5G"   // anchors will search for this name
#define OLED_WIDTH        128
#define OLED_HEIGHT       64
#define OLED_RESET        -1             // no reset pin

Adafruit_SSD1306 display(OLED_WIDTH, OLED_HEIGHT, &Wire, OLED_RESET);
BLEAdvertising* pAdvertising;

float pos_x = 0, pos_y = 0;
String mode_str = "INIT";
int   packet_count = 0;
unsigned long last_poll = 0;

// ── OLED DISPLAY ─────────────────────────────────────────
void updateOLED(float x, float y, String mode, int rssi_count) {
  display.clearDisplay();

  // Header bar
  display.fillRect(0, 0, 128, 14, WHITE);
  display.setTextColor(BLACK);
  display.setTextSize(1);
  display.setCursor(4, 3);
  display.print("5G PRS UAV TRACKER");

  display.setTextColor(WHITE);

  // Position
  display.setCursor(0, 18);
  display.setTextSize(1);
  display.print("X: ");
  display.print(x, 1);
  display.print(" m");

  display.setCursor(0, 28);
  display.print("Y: ");
  display.print(y, 1);
  display.print(" m");

  // Mode (LOS / NLOS / ML_CORRECTED)
  display.setCursor(0, 40);
  display.print("Mode: ");
  display.print(mode);

  // Anchors connected + packets
  display.setCursor(0, 52);
  display.print("Anchors:");
  display.print(rssi_count);
  display.print("  Pkts:");
  display.print(packet_count % 1000);

  display.display();
}

void showBootScreen() {
  display.clearDisplay();
  display.setTextColor(WHITE);
  display.setTextSize(1);
  display.setCursor(10, 5);
  display.print("UAV 5G TRACKER");
  display.setCursor(10, 18);
  display.print("Semester Project");
  display.drawRect(0, 0, 128, 64, WHITE);
  display.setCursor(5, 40);
  display.print("Connecting WiFi...");
  display.display();
}

// ── WIFI + FETCH CORRECTED POSITION ──────────────────────
void fetchPosition() {
  if (WiFi.status() != WL_CONNECTED) return;
  if (millis() - last_poll < 800) return;   // poll every 800ms
  last_poll = millis();

  HTTPClient http;
  String url = "http://" + String(SERVER_IP) + ":" + String(SERVER_PORT) + "/position";
  http.begin(url);
  int code = http.GET();

  if (code == 200) {
    String payload = http.getString();
    StaticJsonDocument<256> doc;
    if (!deserializeJson(doc, payload)) {
      pos_x    = doc["x"]    | 0.0f;
      pos_y    = doc["y"]    | 0.0f;
      mode_str = doc["mode"] | "NLOS";
      int anchors = doc["anchors"] | 0;
      updateOLED(pos_x, pos_y, mode_str, anchors);
    }
  }
  http.end();
}

// ── SETUP ─────────────────────────────────────────────────
void setup() {
  Serial.begin(115200);

  // OLED init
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

  // BLE broadcaster
  BLEDevice::init(BLE_DEVICE_NAME);
  pAdvertising = BLEDevice::getAdvertising();
  BLEAdvertisementData advData;
  advData.setName(BLE_DEVICE_NAME);
  advData.setFlags(0x06);
  pAdvertising->setAdvertisementData(advData);
  pAdvertising->setMinInterval(100);   // advertise every 100ms
  pAdvertising->setMaxInterval(150);
  pAdvertising->start();
  Serial.println("BLE broadcasting as: " + String(BLE_DEVICE_NAME));
}

// ── MAIN LOOP ─────────────────────────────────────────────
void loop() {
  packet_count++;
  fetchPosition();
  delay(50);
}
