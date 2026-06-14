/*
 ============================================================
  ANCHOR FIRMWARE  —  ESP32 WROOM DevKit  (upload to all 4)
 ============================================================
  Role   : Fixed "base station" placed at room corners
  Does   : 1) Scans BLE for the UAV tag
           2) Measures RSSI (signal strength) of the tag
           3) Sends RSSI to Python server via WiFi HTTP

  CHANGE BEFORE UPLOADING TO EACH BOARD:
    → Set ANCHOR_ID to 1, 2, 3, or 4 for each board

  No external wiring needed — just USB power for each anchor.

  Library needed:
    Nothing extra — BLE and WiFi are built into ESP32 Arduino core
 ============================================================
*/

#include <BLEDevice.h>
#include <BLEScan.h>
#include <BLEAdvertisedDevice.h>
#include <WiFi.h>
#include <HTTPClient.h>

// ── CHANGE THIS for each board: 1, 2, 3, or 4 ────────────
#define ANCHOR_ID   1
// ─────────────────────────────────────────────────────────

// ── CONFIG ────────────────────────────────────────────────
const char* WIFI_SSID     = "YOUR_WIFI_NAME";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
const char* SERVER_IP     = "192.168.X.X";          // your laptop IP
const int   SERVER_PORT   = 5000;
const char* TAG_NAME      = "UAV_TAG_5G";            // must match tag firmware
// ─────────────────────────────────────────────────────────

BLEScan* pBLEScan;
int   last_rssi   = -100;
bool  tag_found   = false;
unsigned long last_send = 0;

// ── BLE SCAN CALLBACK ────────────────────────────────────
class MyAdvertisedDeviceCallbacks : public BLEAdvertisedDeviceCallbacks {
  void onResult(BLEAdvertisedDevice device) {
    if (device.haveName() && String(device.getName().c_str()) == TAG_NAME) {
      last_rssi = device.getRSSI();
      tag_found = true;
    }
  }
};

// ── SEND RSSI TO SERVER ───────────────────────────────────
void sendRSSI(int rssi) {
  if (WiFi.status() != WL_CONNECTED) return;

  HTTPClient http;
  String url = "http://" + String(SERVER_IP) + ":" + String(SERVER_PORT) + "/rssi";
  http.begin(url);
  http.addHeader("Content-Type", "application/json");

  // JSON: {"anchor": 1, "rssi": -65}
  String body = "{\"anchor\":" + String(ANCHOR_ID) +
                ",\"rssi\":"   + String(rssi)      + "}";

  int code = http.POST(body);
  if (code == 200) {
    Serial.printf("[Anchor %d] Sent RSSI=%d  →  OK\n", ANCHOR_ID, rssi);
  } else {
    Serial.printf("[Anchor %d] HTTP error: %d\n", ANCHOR_ID, code);
  }
  http.end();
}

void setup() {
  Serial.begin(115200);
  Serial.printf("\n=== ANCHOR %d STARTING ===\n", ANCHOR_ID);

  // WiFi
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("Connecting to WiFi");
  while (WiFi.status() != WL_CONNECTED) {
    delay(500); Serial.print(".");
  }
  Serial.println("\nConnected! IP: " + WiFi.localIP().toString());

  // BLE scanner
  BLEDevice::init("");
  pBLEScan = BLEDevice::getScan();
  pBLEScan->setAdvertisedDeviceCallbacks(new MyAdvertisedDeviceCallbacks());
  pBLEScan->setActiveScan(true);
  pBLEScan->setInterval(100);
  pBLEScan->setWindow(99);
  Serial.printf("Anchor %d ready. Scanning for [%s]...\n", ANCHOR_ID, TAG_NAME);
}

void loop() {
  // Scan BLE for 1 second
  tag_found = false;
  BLEScanResults results = pBLEScan->start(1, false);
  pBLEScan->clearResults();

  if (tag_found) {
    // Send RSSI every 700ms
    if (millis() - last_send > 700) {
      sendRSSI(last_rssi);
      last_send = millis();
    }
  } else {
    Serial.printf("[Anchor %d] Tag not in range\n", ANCHOR_ID);
  }
}
