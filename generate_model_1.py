"""
generate_model.py
=================
Run this ONCE before launching the app:
    python generate_model.py

Creates:
  model/best_model.pkl       — trained RandomForestRegressor
  model/scaler.pkl           — fitted StandardScaler
  charts/actual_vs_predicted.png
  charts/feature_importance.png
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

# ── Create directories ──────────────────────────────────────────────────────
os.makedirs("model",  exist_ok=True)
os.makedirs("charts", exist_ok=True)

np.random.seed(42)
N = 500

print("📊 Generating synthetic training data…")

# ── Synthetic dataset ───────────────────────────────────────────────────────
ai_knowledge = np.random.uniform(0, 10, N)
gpa          = np.random.uniform(4, 10, N)
year         = np.random.randint(1, 6, N).astype(float)

attendance   = ai_knowledge * 10
feedback     = gpa / 2
results      = gpa * 10
experience   = year
method       = ai_knowledge / 2

# Ground-truth effectiveness score (deterministic formula + noise)
score = (
    0.30 * attendance
  + 0.25 * (results / 10)
  + 0.20 * feedback * 10
  + 0.15 * experience * 10
  + 0.10 * method * 10
  + np.random.normal(0, 3, N)
)
score = np.clip(score, 0, 100)

X = np.column_stack([attendance, feedback, results, experience, method])
y = score

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── Scaler ──────────────────────────────────────────────────────────────────
print("⚙️  Fitting StandardScaler…")
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── Model ───────────────────────────────────────────────────────────────────
print("🤖 Training RandomForestRegressor…")
model = RandomForestRegressor(
    n_estimators=150,
    max_depth=10,
    min_samples_split=4,
    random_state=42,
    n_jobs=-1,
)
model.fit(X_train_sc, y_train)

y_pred = model.predict(X_test_sc)
r2  = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
print(f"   R² = {r2:.4f}   MAE = {mae:.3f}")

# ── Save model & scaler ─────────────────────────────────────────────────────
joblib.dump(model,  "model/best_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")
print("✅  model/best_model.pkl  saved")
print("✅  model/scaler.pkl      saved")

# ── Chart 1: Actual vs Predicted ────────────────────────────────────────────
print("🎨 Generating charts…")
fig, ax = plt.subplots(figsize=(7, 6))
fig.patch.set_facecolor("#161b22")
ax.set_facecolor("#1c2128")

scatter = ax.scatter(
    y_test, y_pred,
    c=y_pred, cmap="YlOrBr",
    alpha=0.75, edgecolors="#30363d", s=55, zorder=3
)
lims = [min(y_test.min(), y_pred.min()) - 2,
        max(y_test.max(), y_pred.max()) + 2]
ax.plot(lims, lims, "--", color="#3dd6c0", lw=1.8,
        label="Perfect Prediction", zorder=2)

cbar = fig.colorbar(scatter, ax=ax, pad=0.01)
cbar.ax.yaxis.set_tick_params(color="#8b949e")
plt.setp(cbar.ax.yaxis.get_ticklabels(), color="#8b949e")
cbar.set_label("Predicted Score", color="#8b949e")

ax.set_xlabel("Actual Score",    color="#8b949e", fontsize=11)
ax.set_ylabel("Predicted Score", color="#8b949e", fontsize=11)
ax.set_title(
    f"Actual vs Predicted  |  R² = {r2:.3f}  MAE = {mae:.2f}",
    color="#d4a843", fontsize=13, fontweight="bold", pad=14
)
ax.tick_params(colors="#8b949e")
ax.spines[["top", "right"]].set_visible(False)
for sp in ["left", "bottom"]:
    ax.spines[sp].set_color("#30363d")
ax.legend(facecolor="#1c2128", edgecolor="#30363d", labelcolor="#8b949e")

plt.tight_layout()
plt.savefig("charts/actual_vs_predicted.png", dpi=150,
            bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close(fig)
print("✅  charts/actual_vs_predicted.png  saved")

# ── Chart 2: Feature Importance ─────────────────────────────────────────────
feat_names = ["Attendance", "Feedback", "Results", "Experience", "Method"]
importances = model.feature_importances_
sorted_idx  = np.argsort(importances)
colors_fi   = ["#d4a843", "#3dd6c0", "#a78bfa", "#3fb950", "#ff6b6b"]
sorted_colors = [colors_fi[i] for i in sorted_idx]

fig, ax = plt.subplots(figsize=(7, 4.5))
fig.patch.set_facecolor("#161b22")
ax.set_facecolor("#1c2128")

bars = ax.barh(
    [feat_names[i] for i in sorted_idx],
    importances[sorted_idx],
    color=sorted_colors, edgecolor="none", height=0.55
)
for bar, val in zip(bars, importances[sorted_idx]):
    ax.text(bar.get_width() + 0.003,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}", va="center", color="#e6edf3", fontsize=9)

ax.set_xlabel("Feature Importance (Gini)", color="#8b949e", fontsize=10)
ax.set_title("Feature Importance — Random Forest",
             color="#d4a843", fontsize=13, fontweight="bold", pad=12)
ax.tick_params(colors="#8b949e")
ax.spines[["top", "right", "bottom"]].set_visible(False)
ax.spines["left"].set_color("#30363d")
for t in ax.get_yticklabels():
    t.set_color("#e6edf3")

plt.tight_layout()
plt.savefig("charts/feature_importance.png", dpi=150,
            bbox_inches="tight", facecolor=fig.get_facecolor())
plt.close(fig)
print("✅  charts/feature_importance.png  saved")

print("\n🎉 All files generated! Run:  streamlit run app.py")
