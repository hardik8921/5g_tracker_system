"""
 ============================================================
  LIVE SERVER — UAV 5G PRS Tracking with ML Correction
 ============================================================
  HOW TO RUN:
    1. Connect laptop + all ESP32s to the SAME WiFi/hotspot
    2. Find your laptop IP:
         Windows  → open cmd → ipconfig → IPv4 Address
         Mac/Linux→ ifconfig | grep 'inet '
    3. Paste that IP into all ESP32 firmware files
    4. python live_server.py
    5. Browser → http://localhost:5000/dashboard

  pip install flask numpy scipy scikit-learn
 ============================================================
"""

import numpy as np
import threading
import warnings
from collections import deque
from flask import Flask, request, jsonify
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')

app = Flask(__name__)
np.random.seed(42)

# ── ANCHOR POSITIONS (metres) — measure in your room ──────
# Place 4 anchors at corners of a table or room area
# Format: [x, y, height]
ANCHORS = np.array([
    [0.0, 0.0, 1.2],   # Anchor 1 — front-left
    [2.0, 0.0, 1.2],   # Anchor 2 — front-right
    [2.0, 1.5, 1.2],   # Anchor 3 — back-right
    [0.0, 1.5, 1.2],   # Anchor 4 — back-left
])
N_ANCHORS  = len(ANCHORS)
ROOM_W     = 2.0   # metres
ROOM_H     = 1.5   # metres
RSSI_AT_1M = -55   # calibrate: RSSI when tag is exactly 1m from anchor
PATH_LOSS_N= 2.8   # path loss exponent (2=free space, 3=indoors with walls)
MAX_TRAIL  = 80

# ── SHARED STATE ───────────────────────────────────────────
rssi_latest   = {1: None, 2: None, 3: None, 4: None}
pos_nlos      = [ROOM_W/2, ROOM_H/2]
pos_ml        = [ROOM_W/2, ROOM_H/2]
history_nlos  = deque(maxlen=MAX_TRAIL)
history_ml    = deque(maxlen=MAX_TRAIL)
anchors_alive = 0
state_lock    = threading.Lock()

# ── RSSI → DISTANCE ────────────────────────────────────────
def rssi_to_dist(rssi):
    return 10 ** ((RSSI_AT_1M - rssi) / (10 * PATH_LOSS_N))

# ── TRILATERATION (least squares) ─────────────────────────
def trilaterate(rssi_vec):
    dists = np.clip([rssi_to_dist(r) for r in rssi_vec], 0.05, 8.0)
    def residuals(p):
        p3d = np.array([p[0], p[1], 0.8])
        return np.sum((np.linalg.norm(ANCHORS - p3d, axis=1) - dists) ** 2)
    result = minimize(residuals, [ROOM_W/2, ROOM_H/2], method='Nelder-Mead',
                      options={'xatol':0.01,'fatol':1e-6,'maxiter':2000})
    return result.x[:2] if result.success else None

# ── ML MODEL — train on simulated data ────────────────────
def make_training_data(n=2500):
    positions = np.random.uniform([0, 0], [ROOM_W, ROOM_H], (n, 2))
    X, y = [], []
    for pos in positions:
        p3d = np.array([pos[0], pos[1], 0.8])
        d   = np.linalg.norm(ANCHORS - p3d, axis=1)
        # True RSSI from distance
        true_rssi = RSSI_AT_1M - 10*PATH_LOSS_N*np.log10(np.maximum(d, 0.1))
        # NLOS: some anchors get extra signal loss (= positive range bias)
        mask = np.random.rand(N_ANCHORS) < 0.6
        bias = np.where(mask, np.random.uniform(5, 22, N_ANCHORS), 0)
        meas = true_rssi - bias + np.random.normal(0, 3, N_ANCHORS)
        # Trilaterate with NLOS-corrupted measurements
        est = trilaterate(meas)
        if est is not None:
            X.append(np.concatenate([est, meas, mask.astype(float)]))
            y.append(pos)
    return np.array(X), np.array(y)

print("Training ML correction model on simulated NLOS data...")
Xt, yt = make_training_data(2500)
scaler = StandardScaler()
Xs = scaler.fit_transform(Xt)
rf = RandomForestRegressor(n_estimators=150, max_depth=10,
                           min_samples_leaf=2, random_state=42, n_jobs=-1)
rf.fit(Xs, yt)
print(f"  ML ready — {len(Xt)} training samples.")

def ml_correct(raw_pos, rssi_vec):
    nlos_mask = np.zeros(N_ANCHORS)
    for i, rssi in enumerate(rssi_vec):
        d_meas = rssi_to_dist(rssi)
        d_exp  = np.linalg.norm(ANCHORS[i] - np.array([raw_pos[0], raw_pos[1], 0.8]))
        if d_meas > d_exp * 1.4:
            nlos_mask[i] = 1.0
    feat = np.concatenate([raw_pos, rssi_vec, nlos_mask]).reshape(1, -1)
    corr = rf.predict(scaler.transform(feat))[0]
    return [float(np.clip(corr[0], 0, ROOM_W)), float(np.clip(corr[1], 0, ROOM_H))]

# ── FLASK ENDPOINTS ────────────────────────────────────────
@app.route('/rssi', methods=['POST'])
def receive_rssi():
    global pos_nlos, pos_ml, anchors_alive
    data      = request.get_json(force=True)
    anchor_id = int(data.get('anchor', 0))
    rssi_val  = int(data.get('rssi', -100))
    if anchor_id not in rssi_latest:
        return jsonify({'error': 'bad id'}), 400
    with state_lock:
        rssi_latest[anchor_id] = rssi_val
        ready         = [v for k, v in rssi_latest.items() if v is not None]
        anchors_alive = len(ready)
        if anchors_alive >= 3:
            rv  = np.array([rssi_latest.get(i) or -90 for i in range(1, 5)])
            raw = trilaterate(rv)
            if raw is not None:
                pos_nlos = raw.tolist()
                pos_ml   = ml_correct(raw, rv)
                history_nlos.append(list(pos_nlos))
                history_ml.append(list(pos_ml))
    return jsonify({'status': 'ok'})

@app.route('/position')
def get_position():
    with state_lock:
        alive = sum(1 for v in rssi_latest.values() if v is not None)
        return jsonify({'x': round(pos_ml[0], 2), 'y': round(pos_ml[1], 2),
                        'mode': 'ML_OK' if alive >= 3 else 'WAIT', 'anchors': alive})

@app.route('/data')
def get_data():
    with state_lock:
        return jsonify({'pos_nlos': pos_nlos, 'pos_ml': pos_ml,
                        'anchors': rssi_latest, 'anchors_alive': anchors_alive,
                        'history_nlos': list(history_nlos),
                        'history_ml':   list(history_ml),
                        'room': [ROOM_W, ROOM_H],
                        'anchor_pos': ANCHORS[:, :2].tolist()})

DASHBOARD = open('dashboard.html').read()

@app.route('/dashboard')
def dashboard(): return DASHBOARD

@app.route('/')
def index(): return '<script>location.href="/dashboard"</script>'

if __name__ == '__main__':
    print("\n" + "="*55)
    print("  UAV 5G TRACKER — Live Server")
    print("  Dashboard → http://localhost:5000/dashboard")
    print("\n  Put your laptop IP into ESP32 firmware:")
    print("  Windows: ipconfig   |   Mac/Linux: ifconfig")
    print("="*55 + "\n")
    app.run(host='0.0.0.0', port=5001, debug=False, threaded=True)
