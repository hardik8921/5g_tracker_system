"""
5G PRS UAV Tracking Simulator
============================
Simulates UAV tracking using 5G Positioning Reference Signals (PRS)
under LOS and NLOS conditions, with ML-based error correction.

Pipeline:
  1. Generate UAV 3D trajectory
  2. Simulate 5G PRS TDoA measurements (LOS + NLOS)
  3. Estimate position via Least Squares solver
  4. Train Random Forest regressor to correct NLOS errors
  5. Compare: True | LOS | NLOS | ML-Corrected
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

# ─────────────────────────────────────────────
# 1. SCENARIO SETUP
# ─────────────────────────────────────────────
C = 3e8  # speed of light (m/s)

# gNB (base station) positions [x, y, z] in meters (urban layout)
GNB = np.array([
    [   0,    0,  30],
    [ 500,    0,  30],
    [ 500,  500,  30],
    [   0,  500,  30],
    [ 250,  250,  25],   # central gNB
])
N_GNB = len(GNB)

# UAV trajectory: figure-8 at 120m altitude over urban area
N_POINTS = 300
t = np.linspace(0, 2 * np.pi, N_POINTS)
traj_x = 200 + 180 * np.sin(t)
traj_y = 250 + 120 * np.sin(2 * t) / 2
traj_z = 120 + 10 * np.sin(3 * t)          # slight altitude variation
TRUE_TRAJ = np.stack([traj_x, traj_y, traj_z], axis=1)

# ─────────────────────────────────────────────
# 2. CHANNEL MODEL — LOS vs NLOS
# ─────────────────────────────────────────────

def compute_true_toa(pos, gnbs):
    """True ToA from each gNB (seconds)."""
    dists = np.linalg.norm(gnbs - pos, axis=1)
    return dists / C

def los_toa(pos, gnbs, sigma_los=3.0):
    """LOS ToA: add small Gaussian noise (3 m range error ~ 10ns)."""
    true_toa = compute_true_toa(pos, gnbs)
    noise = np.random.normal(0, sigma_los / C, size=N_GNB)
    return true_toa + noise

def nlos_toa(pos, gnbs, sigma_nlos=12.0, bias_max=60.0, nlos_frac=0.65):
    """
    NLOS ToA: positive bias + larger noise on a random subset of gNBs.
    nlos_frac  — fraction of gNBs in NLOS at any time step
    bias_max   — max extra range error due to reflections (m)
    sigma_nlos — std dev of NLOS ranging noise (m)
    """
    true_toa = compute_true_toa(pos, gnbs)
    noise    = np.random.normal(0, sigma_nlos / C, size=N_GNB)
    bias     = np.zeros(N_GNB)
    nlos_mask = np.random.rand(N_GNB) < nlos_frac
    bias[nlos_mask] = np.random.uniform(5, bias_max, size=nlos_mask.sum()) / C
    return true_toa + noise + bias, nlos_mask

# ─────────────────────────────────────────────
# 3. TDOA LEAST-SQUARES POSITION SOLVER
# ─────────────────────────────────────────────

def tdoa_ls_solve(toa_vec, gnbs, ref_idx=0, init_pos=None):
    """
    Solves for 3D position using TDoA from a reference gNB.
    Uses nonlinear least squares (Nelder-Mead).
    """
    tdoa = toa_vec - toa_vec[ref_idx]

    def residuals(p):
        d = np.linalg.norm(gnbs - p, axis=1)
        d_ref = np.linalg.norm(gnbs[ref_idx] - p)
        pred_tdoa = (d - d_ref) / C
        diff = pred_tdoa - tdoa
        return np.dot(diff, diff)

    x0 = init_pos if init_pos is not None else np.array([250., 250., 120.])
    result = minimize(residuals, x0, method='Nelder-Mead',
                      options={'xatol': 0.1, 'fatol': 1e-10, 'maxiter': 5000})
    return result.x

# ─────────────────────────────────────────────
# 4. SIMULATE ALL POSITIONS
# ─────────────────────────────────────────────
print("Simulating 5G PRS measurements...")

los_estimates  = np.zeros((N_POINTS, 3))
nlos_estimates = np.zeros((N_POINTS, 3))
nlos_features  = []   # for ML training

prev_los  = np.array([250., 250., 120.])
prev_nlos = np.array([250., 250., 120.])

for i, pos in enumerate(TRUE_TRAJ):
    # LOS
    toa_l = los_toa(pos, GNB)
    est_l = tdoa_ls_solve(toa_l, GNB, init_pos=prev_los)
    los_estimates[i] = est_l
    prev_los = est_l

    # NLOS
    toa_n, nlos_mask = nlos_toa(pos, GNB)
    est_n = tdoa_ls_solve(toa_n, GNB, init_pos=prev_nlos)
    nlos_estimates[i] = est_n
    prev_nlos = est_n

    # Features for ML: estimated position + TDoA residuals + NLOS mask
    true_toa = compute_true_toa(pos, GNB)
    tdoa_residuals = (toa_n - toa_n[0]) - (true_toa - true_toa[0])
    feat = np.concatenate([est_n, tdoa_residuals, nlos_mask.astype(float)])
    nlos_features.append(feat)

nlos_features = np.array(nlos_features)
print(f"  Done. Generated {N_POINTS} trajectory points.")

# ─────────────────────────────────────────────
# 5. ML MODEL — RANDOM FOREST ERROR CORRECTOR
# ─────────────────────────────────────────────
print("Training ML error correction model...")

TRAIN_SPLIT = int(0.70 * N_POINTS)

X_train = nlos_features[:TRAIN_SPLIT]
y_train = TRUE_TRAJ[:TRAIN_SPLIT]
X_test  = nlos_features[TRAIN_SPLIT:]
y_test  = TRUE_TRAJ[TRAIN_SPLIT:]

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

rf = RandomForestRegressor(
    n_estimators=200,
    max_depth=12,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)
rf.fit(X_train_s, y_train)

ml_corrected_test = rf.predict(X_test_s)
print(f"  RF trained on {TRAIN_SPLIT} pts, tested on {N_POINTS - TRAIN_SPLIT} pts.")

# Also correct full trajectory (for plotting)
X_all_s = scaler.transform(nlos_features)
ml_corrected_all = rf.predict(X_all_s)

# ─────────────────────────────────────────────
# 6. ERROR METRICS
# ─────────────────────────────────────────────

def pos_error(est, true):
    return np.linalg.norm(est - true, axis=1)

err_los  = pos_error(los_estimates,     TRUE_TRAJ)
err_nlos = pos_error(nlos_estimates,    TRUE_TRAJ)
err_ml   = pos_error(ml_corrected_all,  TRUE_TRAJ)

# Test-set only for fair ML comparison
err_nlos_test = pos_error(nlos_estimates[TRAIN_SPLIT:], y_test)
err_ml_test   = pos_error(ml_corrected_test, y_test)

rmse_los  = np.sqrt(mean_squared_error(TRUE_TRAJ, los_estimates))
rmse_nlos = np.sqrt(mean_squared_error(TRUE_TRAJ, nlos_estimates))
rmse_ml   = np.sqrt(mean_squared_error(y_test, ml_corrected_test))

p90_los  = np.percentile(err_los, 90)
p90_nlos = np.percentile(err_nlos, 90)
p90_ml   = np.percentile(err_ml_test, 90)

print(f"\n{'Method':<20} {'RMSE (m)':>10} {'90th %ile (m)':>14} {'Mean err (m)':>13}")
print("-" * 60)
print(f"{'LOS (5G PRS)':<20} {rmse_los:>10.2f} {p90_los:>14.2f} {err_los.mean():>13.2f}")
print(f"{'NLOS (biased)':<20} {rmse_nlos:>10.2f} {p90_nlos:>14.2f} {err_nlos.mean():>13.2f}")
print(f"{'ML Corrected':<20} {rmse_ml:>10.2f} {p90_ml:>14.2f} {err_ml_test.mean():>13.2f}")

# ─────────────────────────────────────────────
# 7. VISUALISATIONS
# ─────────────────────────────────────────────
print("\nGenerating plots...")

COLORS = {
    'true':  '#00e5ff',
    'los':   '#69ff47',
    'nlos':  '#ff4444',
    'ml':    '#ffd700',
    'gnb':   '#ffffff',
    'bg':    '#0a0e1a',
    'panel': '#0f1525',
    'grid':  '#1a2035',
}

plt.rcParams.update({
    'figure.facecolor':  COLORS['bg'],
    'axes.facecolor':    COLORS['panel'],
    'axes.edgecolor':    COLORS['grid'],
    'axes.labelcolor':   '#b0bec5',
    'xtick.color':       '#607080',
    'ytick.color':       '#607080',
    'grid.color':        COLORS['grid'],
    'text.color':        '#cfd8dc',
    'font.family':       'monospace',
    'font.size':         9,
})

fig = plt.figure(figsize=(18, 12), facecolor=COLORS['bg'])
fig.suptitle(
    "5G PRS UAV Tracking Simulator  |  LOS vs NLOS vs ML-Corrected",
    fontsize=15, fontweight='bold', color='white', y=0.98
)

gs = GridSpec(2, 3, figure=fig, hspace=0.38, wspace=0.32,
              left=0.06, right=0.97, top=0.93, bottom=0.06)

# ── Plot 1: 3D trajectory ──────────────────────
ax1 = fig.add_subplot(gs[0, :2], projection='3d')
ax1.set_facecolor(COLORS['panel'])

ax1.plot(*TRUE_TRAJ.T,           color=COLORS['true'],  lw=1.8, label='True trajectory',  zorder=5)
ax1.plot(*los_estimates.T,       color=COLORS['los'],   lw=1.0, alpha=0.75, label='LOS estimate',      zorder=3)
ax1.plot(*nlos_estimates.T,      color=COLORS['nlos'],  lw=1.0, alpha=0.75, label='NLOS estimate',     zorder=3)
ax1.plot(*ml_corrected_all.T,    color=COLORS['ml'],    lw=1.2, alpha=0.90, label='ML corrected',      zorder=4)

ax1.scatter(*GNB.T, c=COLORS['gnb'], s=60, marker='^', zorder=6, label='gNB towers')
for i, g in enumerate(GNB):
    ax1.text(g[0], g[1], g[2]+8, f'gNB{i+1}', fontsize=7, color='#90a4ae')

ax1.set_xlabel('X (m)'); ax1.set_ylabel('Y (m)'); ax1.set_zlabel('Altitude (m)')
ax1.set_title('3D UAV Trajectory Comparison', color='white', pad=8, fontsize=10)
ax1.tick_params(colors='#607080', labelsize=7)
ax1.xaxis.pane.fill = False; ax1.yaxis.pane.fill = False; ax1.zaxis.pane.fill = False
ax1.xaxis.pane.set_edgecolor(COLORS['grid'])
ax1.yaxis.pane.set_edgecolor(COLORS['grid'])
ax1.zaxis.pane.set_edgecolor(COLORS['grid'])
ax1.legend(loc='upper left', fontsize=7.5, framealpha=0.3,
           facecolor=COLORS['panel'], edgecolor=COLORS['grid'])

# ── Plot 2: CDF of errors ──────────────────────
ax2 = fig.add_subplot(gs[0, 2])
for err, color, label in [
    (err_los,       COLORS['true'], f'LOS  (RMSE={rmse_los:.1f}m)'),
    (err_nlos,      COLORS['nlos'], f'NLOS (RMSE={rmse_nlos:.1f}m)'),
    (err_ml_test,   COLORS['ml'],   f'ML   (RMSE={rmse_ml:.1f}m)'),
]:
    sorted_e = np.sort(err)
    cdf = np.arange(1, len(sorted_e)+1) / len(sorted_e)
    ax2.plot(sorted_e, cdf, color=color, lw=2)
    ax2.axvline(np.percentile(err, 90), color=color, lw=0.8, linestyle='--', alpha=0.5)

ax2.set_xlabel('Position Error (m)'); ax2.set_ylabel('CDF')
ax2.set_title('CDF of Positioning Error', color='white', fontsize=10)
ax2.legend([f'LOS  (RMSE={rmse_los:.1f}m)',
            f'NLOS (RMSE={rmse_nlos:.1f}m)',
            f'ML   (RMSE={rmse_ml:.1f}m)'],
           fontsize=7.5, framealpha=0.3, facecolor=COLORS['panel'],
           edgecolor=COLORS['grid'])
ax2.grid(True, alpha=0.3)
ax2.set_xlim(left=0)

# ── Plot 3: Error over time ─────────────────────
ax3 = fig.add_subplot(gs[1, :2])
time_ax = np.arange(N_POINTS)
ax3.fill_between(time_ax, err_nlos, alpha=0.2, color=COLORS['nlos'])
ax3.plot(time_ax, err_los,  color=COLORS['los'],  lw=1.2, label=f'LOS (mean={err_los.mean():.1f}m)')
ax3.plot(time_ax, err_nlos, color=COLORS['nlos'], lw=1.2, label=f'NLOS (mean={err_nlos.mean():.1f}m)')
ax3.plot(time_ax, err_ml,   color=COLORS['ml'],   lw=1.5, label=f'ML corrected (mean={err_ml.mean():.1f}m)')
ax3.axvline(TRAIN_SPLIT, color='#607080', lw=1, linestyle=':', alpha=0.8)
ax3.text(TRAIN_SPLIT + 3, ax3.get_ylim()[1] * 0.9, 'train | test', fontsize=7.5, color='#90a4ae')
ax3.set_xlabel('Time step'); ax3.set_ylabel('3D Position Error (m)')
ax3.set_title('Tracking Error Over Time', color='white', fontsize=10)
ax3.legend(fontsize=8, framealpha=0.3, facecolor=COLORS['panel'], edgecolor=COLORS['grid'])
ax3.grid(True, alpha=0.3)

# ── Plot 4: RMSE bar chart ──────────────────────
ax4 = fig.add_subplot(gs[1, 2])
methods = ['LOS\n(5G PRS)', 'NLOS\n(no fix)', 'ML\nCorrected']
rmses   = [rmse_los, rmse_nlos, rmse_ml]
colors  = [COLORS['los'], COLORS['nlos'], COLORS['ml']]
bars    = ax4.bar(methods, rmses, color=colors, width=0.5,
                  edgecolor=COLORS['grid'], linewidth=0.8)
for bar, val in zip(bars, rmses):
    ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f'{val:.1f}m', ha='center', va='bottom', fontsize=9, fontweight='bold',
             color='white')

# Improvement annotation
improvement = (rmse_nlos - rmse_ml) / rmse_nlos * 100
ax4.annotate('', xy=(2, rmse_ml + 1), xytext=(1, rmse_nlos - 1),
             arrowprops=dict(arrowstyle='->', color='#ffd700', lw=1.5))
ax4.text(1.5, (rmse_ml + rmse_nlos)/2,
         f'{improvement:.0f}%\nimproved', ha='center', fontsize=8.5,
         color=COLORS['ml'], fontweight='bold')

ax4.set_ylabel('RMSE (m)')
ax4.set_title('Method Comparison (RMSE)', color='white', fontsize=10)
ax4.grid(True, axis='y', alpha=0.3)
ax4.set_ylim(0, rmse_nlos * 1.35)

plt.savefig('uav_5g_results.png',
            dpi=150,
            bbox_inches='tight',
            facecolor=COLORS['bg'])

# ─────────────────────────────────────────────
# 8. FEATURE IMPORTANCE
# ─────────────────────────────────────────────
fig2, ax = plt.subplots(figsize=(10, 4), facecolor=COLORS['bg'])
ax.set_facecolor(COLORS['panel'])

feat_names = ['Est X', 'Est Y', 'Est Z',
              'TDoA res 1','TDoA res 2','TDoA res 3','TDoA res 4','TDoA res 5',
              'NLOS flag 1','NLOS flag 2','NLOS flag 3','NLOS flag 4','NLOS flag 5']
importances = rf.feature_importances_
idx = np.argsort(importances)[::-1]

ax.bar(range(len(importances)), importances[idx],
       color=[COLORS['ml'] if i < 3 else COLORS['los'] if i < 8 else COLORS['nlos']
              for i in range(len(importances))],
       edgecolor=COLORS['grid'], linewidth=0.6)
ax.set_xticks(range(len(importances)))
ax.set_xticklabels([feat_names[i] for i in idx], rotation=35, ha='right', fontsize=8)
ax.set_ylabel('Feature Importance')
ax.set_title('ML Model — Feature Importance\n(what the Random Forest learned to use for correction)',
             color='white', fontsize=10)
ax.grid(True, axis='y', alpha=0.3)

legend_handles = [
    mpatches.Patch(color=COLORS['ml'],   label='Position estimate features'),
    mpatches.Patch(color=COLORS['los'],  label='TDoA residual features'),
    mpatches.Patch(color=COLORS['nlos'], label='NLOS detection flags'),
]
ax.legend(handles=legend_handles, fontsize=8, framealpha=0.3,
          facecolor=COLORS['panel'], edgecolor=COLORS['grid'])

fig2.tight_layout()
plt.savefig('uav_5g_results.png',
            dpi=150,
            bbox_inches='tight',
            facecolor=COLORS['bg'])
print("Saved: uav_5g_feature_importance.png")
print("\nAll done.")