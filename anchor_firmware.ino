/*
 ============================================================
  ANCHOR FIRMWARE  —  ESP32 WROOM DevKit  (upload to all 4)
 ============================================================
  Role   : Fixed "base station" placed at room corners
  Does   : 1) Scans BLE for the UAV tag
           2) Measures RSSI (signal strength) of the tag
           3) Sends RSSI to Python server via WiFi HTTP

  NOTE: No changes needed in v2. The anchor firmware is the
  same — it just measures and reports RSSI. The server now
  handles 3D trilateration and ML correction.

  CHANGE BEFORE UPLOADING TO EACH BOARD:
    → Set ANCHOR_ID to 1, 2, 3, or 4 for each board

  ALSO UPDATE anchor Z heights in live_server.py:
    ANCHORS = np.array([
        [0.0, 0.0, 0.5],   # A1 — front-left,  low
        [2.0, 0.0, 1.5],   # A2 — front-right, high
        [2.0, 1.5, 0.5],   # A3 — back-right,  low
        [0.0, 1.5, 1.5],   # A4 — back-left,   high
    ])
  Measure and enter real anchor heights for best accuracy.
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

const char* WIFI_SSID     = "YOUR_WIFI_NAME";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
const char* SERVER_IP     = "192.168.X.X";
const int   SERVER_PORT   = 5000;
const char* TAG_NAME      = "UAV_TAG_5G";

BLEScan* pBLEScan;
int   last_rssi = -100;
bool  tag_found = false;
unsigned long last_send = 0;

class MyAdvertisedDeviceCallbacks : public BLEAdvertisedDeviceCallbacks {
  void onResult(BLEAdvertisedDevice device) {
    if (device.haveName() && String(device.getName().c_str()) == TAG_NAME) {
      last_rssi = device.getRSSI();
      tag_found = true;
    }
  }
};

void sendRSSI(int rssi) {
  if (WiFi.status() != WL_CONNECTED) return;
  HTTPClient http;
  String url = "http://" + String(SERVER_IP) + ":" + String(SERVER_PORT) + "/rssi";
  http.begin(url);
  http.addHeader("Content-Type", "application/json");
  String body = "{\"anchor\":" + String(ANCHOR_ID) + ",\"rssi\":" + String(rssi) + "}";
  int code = http.POST(body);
  Serial.printf("[Anchor %d] RSSI=%d  HTTP=%d\n", ANCHOR_ID, rssi, code);
  http.end();
}

void setup() {
  Serial.begin(115200);
  Serial.printf("\n=== ANCHOR %d STARTING ===\n", ANCHOR_ID);
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print("Connecting WiFi");
  while (WiFi.status() != WL_CONNECTED) { delay(500); Serial.print("."); }
  Serial.println("\nIP: " + WiFi.localIP().toString());
  BLEDevice::init("");
  pBLEScan = BLEDevice::getScan();
  pBLEScan->setAdvertisedDeviceCallbacks(new MyAdvertisedDeviceCallbacks());
  pBLEScan->setActiveScan(true);
  pBLEScan->setInterval(100);
  pBLEScan->setWindow(99);
  Serial.printf("Anchor %d ready. Scanning for [%s]...\n", ANCHOR_ID, TAG_NAME);
}

void loop() {
  tag_found = false;
  BLEScanResults results = pBLEScan->start(1, false);
  pBLEScan->clearResults();
  if (tag_found) {
    if (millis() - last_send > 700) {
      sendRSSI(last_rssi);
      last_send = millis();
    }
  } else {
    Serial.printf("[Anchor %d] Tag not in range\n", ANCHOR_ID);
  }
}
