"""
 ============================================================
  LIVE SERVER — UAV 5G PRS Tracking with 3D ML Correction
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
  CHANGES vs v1:
    • Anchors now have Z heights (not all at same height)
    • UAV tag Z coordinate is tracked and varies freely
    • trilaterate() solves for full (x, y, z)
    • ML trains on 3D positions — corrects all three axes
    • /position and /data endpoints return z as well
    • Dashboard shows a live 3D WebGL plot (Three.js)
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
# Place 4 anchors at different heights too for better Z resolution
# Format: [x, y, z]  ← all three axes now
ANCHORS = np.array([
    [0.0, 0.0, 0.5],   # Anchor 1 — front-left,  low
    [2.0, 0.0, 1.5],   # Anchor 2 — front-right, high
    [2.0, 1.5, 0.5],   # Anchor 3 — back-right,  low
    [0.0, 1.5, 1.5],   # Anchor 4 — back-left,   high
])
N_ANCHORS  = len(ANCHORS)

# Room / flight volume bounds (metres)
ROOM_W     = 2.0   # X range: 0 → ROOM_W
ROOM_H     = 1.5   # Y range: 0 → ROOM_H
ROOM_Z_MIN = 0.2   # minimum UAV altitude
ROOM_Z_MAX = 2.0   # maximum UAV altitude

# Initial guess for unknown position
INIT_X = ROOM_W / 2
INIT_Y = ROOM_H / 2
INIT_Z = (ROOM_Z_MIN + ROOM_Z_MAX) / 2

RSSI_AT_1M  = -55   # calibrate: RSSI when tag is exactly 1 m from anchor
PATH_LOSS_N = 2.8   # path loss exponent (2 = free space, 3 = indoors)
MAX_TRAIL   = 80

# ── SHARED STATE ───────────────────────────────────────────
rssi_latest   = {1: None, 2: None, 3: None, 4: None}
pos_nlos      = [INIT_X, INIT_Y, INIT_Z]
pos_ml        = [INIT_X, INIT_Y, INIT_Z]
history_nlos  = deque(maxlen=MAX_TRAIL)
history_ml    = deque(maxlen=MAX_TRAIL)
anchors_alive = 0
state_lock    = threading.Lock()

# ── RSSI → DISTANCE ────────────────────────────────────────
def rssi_to_dist(rssi):
    return 10 ** ((RSSI_AT_1M - rssi) / (10 * PATH_LOSS_N))

# ── TRILATERATION — full 3D least squares ─────────────────
def trilaterate(rssi_vec):
    """Solve for (x, y, z) from 4 RSSI measurements."""
    dists = np.clip([rssi_to_dist(r) for r in rssi_vec], 0.05, 10.0)

    def residuals(p):
        return np.sum((np.linalg.norm(ANCHORS - p, axis=1) - dists) ** 2)

    result = minimize(
        residuals,
        [INIT_X, INIT_Y, INIT_Z],
        method='Nelder-Mead',
        options={'xatol': 0.01, 'fatol': 1e-6, 'maxiter': 3000}
    )
    if result.success or result.fun < 0.5:   # accept near-converged too
        x = float(np.clip(result.x[0], 0, ROOM_W))
        y = float(np.clip(result.x[1], 0, ROOM_H))
        z = float(np.clip(result.x[2], ROOM_Z_MIN, ROOM_Z_MAX))
        return [x, y, z]
    return None

# ── ML MODEL — train on simulated 3D data ─────────────────
def make_training_data(n=2500):
    """
    Simulate n random 3D positions inside the flight volume.
    For each, compute true RSSI from each anchor, corrupt with
    NLOS bias and noise, trilaterate, then record
    (raw_trilat_xyz + measured_rssi + nlos_mask) → true_xyz.
    """
    # Random UAV positions anywhere in the 3D volume
    xs = np.random.uniform(0,        ROOM_W,   n)
    ys = np.random.uniform(0,        ROOM_H,   n)
    zs = np.random.uniform(ROOM_Z_MIN, ROOM_Z_MAX, n)
    positions = np.stack([xs, ys, zs], axis=1)   # (n, 3)

    X, y = [], []
    for pos in positions:
        d_true = np.linalg.norm(ANCHORS - pos, axis=1)           # true distances

        # True RSSI
        true_rssi = RSSI_AT_1M - 10 * PATH_LOSS_N * np.log10(np.maximum(d_true, 0.1))

        # NLOS: random subset of anchors get extra signal attenuation
        nlos_mask = (np.random.rand(N_ANCHORS) < 0.6).astype(float)
        bias      = nlos_mask * np.random.uniform(5, 22, N_ANCHORS)
        meas_rssi = true_rssi - bias + np.random.normal(0, 3, N_ANCHORS)

        est = trilaterate(meas_rssi)
        if est is not None:
            feat = np.concatenate([est, meas_rssi, nlos_mask])   # 3+4+4 = 11 features
            X.append(feat)
            y.append(pos)   # ground-truth 3D position

    return np.array(X), np.array(y)


print("Training 3D ML correction model on simulated NLOS data...")
Xt, yt = make_training_data(2500)
scaler = StandardScaler()
Xs     = scaler.fit_transform(Xt)
rf = RandomForestRegressor(
    n_estimators=150, max_depth=10,
    min_samples_leaf=2, random_state=42, n_jobs=-1
)
rf.fit(Xs, yt)   # predicts [x, y, z] simultaneously
print(f"  ML ready — {len(Xt)} training samples, output: [x, y, z].")


def ml_correct(raw_pos, rssi_vec):
    """
    Build feature vector from raw trilaterated position + RSSI,
    detect likely NLOS anchors, run ML correction for all 3 axes.
    """
    nlos_mask = np.zeros(N_ANCHORS)
    for i, rssi in enumerate(rssi_vec):
        d_meas = rssi_to_dist(rssi)
        d_exp  = np.linalg.norm(ANCHORS[i] - np.array(raw_pos))
        if d_meas > d_exp * 1.4:
            nlos_mask[i] = 1.0

    feat = np.concatenate([raw_pos, rssi_vec, nlos_mask]).reshape(1, -1)
    corr = rf.predict(scaler.transform(feat))[0]   # [x_corr, y_corr, z_corr]

    return [
        float(np.clip(corr[0], 0,        ROOM_W)),
        float(np.clip(corr[1], 0,        ROOM_H)),
        float(np.clip(corr[2], ROOM_Z_MIN, ROOM_Z_MAX)),
    ]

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
        ready         = [v for v in rssi_latest.values() if v is not None]
        anchors_alive = len(ready)
        if anchors_alive >= 3:
            rv  = np.array([rssi_latest.get(i) or -90 for i in range(1, 5)])
            raw = trilaterate(rv)
            if raw is not None:
                pos_nlos = raw
                new_ml = ml_correct(raw, rv)
                alpha = 0.3
                pos_ml = [
                     alpha * new_ml[0] + (1 - alpha) * pos_ml[0],
                     alpha * new_ml[1] + (1 - alpha) * pos_ml[1],
                     alpha * new_ml[2] + (1 - alpha) * pos_ml[2],
                     ]
                history_nlos.append(list(pos_nlos))
                history_ml.append(list(pos_ml))
                

    return jsonify({'status': 'ok'})


@app.route('/position')
def get_position():
    with state_lock:
        alive = sum(1 for v in rssi_latest.values() if v is not None)
        return jsonify({
            'x':    round(pos_ml[0], 2),
            'y':    round(pos_ml[1], 2),
            'z':    round(pos_ml[2], 2),
            'mode': 'ML_OK' if alive >= 3 else 'WAIT',
            'anchors': alive,
        })


@app.route('/data')
def get_data():
    with state_lock:
        return jsonify({
            'pos_nlos':      pos_nlos,
            'pos_ml':        pos_ml,
            'anchors':       rssi_latest,
            'anchors_alive': anchors_alive,
            'history_nlos':  list(history_nlos),
            'history_ml':    list(history_ml),
            'room':          [ROOM_W, ROOM_H, ROOM_Z_MAX],
            'anchor_pos':    ANCHORS.tolist(),
            'z_range':       [ROOM_Z_MIN, ROOM_Z_MAX],
        })


# Serve the dashboard HTML from the same folder
import os
_dir = os.path.dirname(os.path.abspath(__file__))

@app.route('/dashboard')
def dashboard():
    with open(os.path.join(_dir, 'dashboard.html'), encoding='utf-8') as f:
        return f.read()

@app.route('/')
def index():
    return '<script>location.href="/dashboard"</script>'


if __name__ == '__main__':
    print("\n" + "=" * 55)
    print("  UAV 5G 3D TRACKER - Live Server")
    print("  Dashboard -> http://localhost:5000/dashboard")
    print("\n  Put your laptop IP into ESP32 firmware:")
    print("  Windows: ipconfig   |   Mac/Linux: ifconfig")
    print("=" * 55 + "\n")
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)