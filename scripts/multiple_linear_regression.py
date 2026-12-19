"""
multiple_linear_regression.py
-----------------------------
Implementation B: multiple linear regression (three features) trained with
batch gradient descent, using only Python, NumPy and Matplotlib.

Run it from the repository root:

    python scripts/multiple_linear_regression.py

Outputs (written to images/):
    impl_b_loss.png         - MSE loss at every iteration
    impl_b_predictions.png  - predicted vs actual prices
    impl_b_plane.png        - 3D regression plane for a two-feature model
"""

# >>> b_setup
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

Path("images").mkdir(exist_ok=True)   # figures are saved here

# >>> b_data
# --- Step 1: create a synthetic house-price dataset -------------------------
rng = np.random.default_rng(7)
m = 40                                                   # number of houses

area = rng.uniform(50, 200, m)                           # m²
bedrooms = np.clip(np.round(area / 60 + rng.normal(0, 0.9, m)), 1, 5)
bathrooms = np.clip(np.round(area / 90 + rng.normal(0, 0.6, m)), 1, 3)

# The "hidden truth" that generates the prices (same illustrative values as README section 12)
true_weights = np.array([8000.0, 40000.0, 25000.0])      # MAD per m², per bedroom, per bathroom
true_bias = 100000.0                                     # MAD

X = np.column_stack([area, bedrooms, bathrooms])         # feature matrix, shape (40, 3)
y = X @ true_weights + true_bias + rng.normal(0, 40000, m)   # prices in MAD, shape (40,)

print("X shape:", X.shape, "| y shape:", y.shape)
print("First 3 houses (area, bedrooms, bathrooms):\n", X[:3])

# >>> b_scaling
# --- Preprocessing: feature scaling (explained in the README) ----------------
# 1) Standardise each feature column: subtract its mean, divide by its std.
X_mean = X.mean(axis=0)                  # shape (3,)  one mean per feature
X_std = X.std(axis=0)                    # shape (3,)  one std per feature
X_scaled = (X - X_mean) / X_std          # NumPy broadcasts (3,) across all 40 rows

# 2) Express prices in units of 100,000 MAD so the numbers stay small.
PRICE_UNIT = 100_000
y_scaled = y / PRICE_UNIT

print("\nScaled feature means (should be ~0):", X_scaled.mean(axis=0).round(6))
print("Scaled feature stds  (should be  1):", X_scaled.std(axis=0).round(6))

# >>> b_functions
# --- Step 3: prediction  ->  y_hat = X @ w + b -------------------------------
def predict(X, weights, bias):
    # (m, n_features) @ (n_features,)  ->  (m,)    then + bias for every house
    return X @ weights + bias


# --- Step 4: MSE loss ---------------------------------------------------------
def compute_loss(y, y_pred):
    return np.mean((y_pred - y) ** 2)


# --- Steps 5 and 6: gradients for every weight and for the bias -------------
#   dL/dw_j = (2/m) * sum((y_hat - y) * x_j)      for each feature j
#   dL/db   = (2/m) * sum( y_hat - y        )
def compute_gradients(X, y, weights, bias):
    m = X.shape[0]
    y_pred = predict(X, weights, bias)
    error = y_pred - y                       # shape (m,)
    dw = (2 / m) * (X.T @ error)             # (n_features, m) @ (m,) -> (n_features,)
    db = (2 / m) * np.sum(error)
    return dw, db

# >>> b_gradcheck
# Check: the matrix form X.T @ error equals the "one weight at a time" formula.
w_test, b_test = np.array([0.1, -0.2, 0.3]), 0.5
dw, db = compute_gradients(X_scaled, y_scaled, w_test, b_test)
error = predict(X_scaled, w_test, b_test) - y_scaled
dw_loop = np.array([(2 / m) * np.sum(error * X_scaled[:, j]) for j in range(3)])
print("\nMatrix gradient:", dw.round(6))
print("Loop gradient:  ", dw_loop.round(6))
assert np.allclose(dw, dw_loop)

# >>> b_train
# --- Steps 2, 7 and 8: initialise, update, repeat ------------------------------
def train(X, y, learning_rate, n_iterations):
    n_features = X.shape[1]
    weights = np.zeros(n_features)           # Step 2: one weight per feature, all 0
    bias = 0.0                               #         and a single bias
    loss_history = []

    for i in range(n_iterations):
        loss_history.append(compute_loss(y, predict(X, weights, bias)))

        dw, db = compute_gradients(X, y, weights, bias)
        weights = weights - learning_rate * dw          # all weights updated at once
        bias = bias - learning_rate * db

    loss_history.append(compute_loss(y, predict(X, weights, bias)))
    return weights, bias, loss_history


learning_rate = 0.1
n_iterations = 300
weights_s, bias_s, loss_history = train(X_scaled, y_scaled, learning_rate, n_iterations)

print(f"\nLoss at start: {loss_history[0]:.4f}  ->  loss at end: {loss_history[-1]:.4f}")
assert loss_history[-1] < loss_history[0]
assert all(a >= b - 1e-12 for a, b in zip(loss_history, loss_history[1:]))   # never goes up

# >>> b_scaling_demo
# What would happen WITHOUT feature scaling? Same learning rate, raw features:
with np.errstate(all="ignore"):          # we expect overflow warnings, so silence them
    _, _, raw_losses = train(X, y_scaled, learning_rate, 8)
print("\nLoss with RAW features and alpha = 0.1, first iterations:")
print([f"{loss:.3g}" for loss in raw_losses])

# >>> b_params
# --- Step 9: display the learned parameters (converted back to real units) ----
# The model learned on scaled data:  y_scaled = sum(w_s * (x - mean)/std) + b_s
# Re-expanding that formula gives weights and a bias for the ORIGINAL units:
weights = weights_s * PRICE_UNIT / X_std
bias = (bias_s - np.sum(weights_s * X_mean / X_std)) * PRICE_UNIT

names = ["area (MAD per m²)", "bedrooms (MAD each)", "bathrooms (MAD each)"]
print("\nLearned parameters in original units (MAD):")
for name, w_learned, w_true in zip(names, weights, true_weights):
    print(f"  {name:<22} learned = {w_learned:>10,.0f}   hidden truth = {w_true:>8,.0f}")
print(f"  {'bias (MAD)':<22} learned = {bias:>10,.0f}   hidden truth = {true_bias:>8,.0f}")

# Cross-check with NumPy's direct least-squares solver (no gradient descent involved):
A = np.column_stack([X, np.ones(m)])                  # extra column of 1s stands for the bias
solution = np.linalg.lstsq(A, y, rcond=None)[0]
print("\nnp.linalg.lstsq check:", solution.round(0))
print("Gradient descent:     ", np.append(weights, bias).round(0))

# >>> b_compare
# --- Step 10: compare predictions with actual prices -------------------------
y_pred = predict(X, weights, bias)                   # original units: X @ weights + bias

print("\n  area  bed  bath |     actual |  predicted |   residual")
for i in range(8):
    a, bd, ba = X[i]
    print(f"  {a:4.0f}  {bd:3.0f}  {ba:4.0f} | {y[i]:>10,.0f} | {y_pred[i]:>10,.0f} | {y[i] - y_pred[i]:>10,.0f}")

mse_mad = compute_loss(y, y_pred)
print(f"\nMSE in MAD²: {mse_mad:,.0f}   (square root = {np.sqrt(mse_mad):,.0f} MAD, a typical error size)")

# >>> b_plots
# --- Step 11: loss over iterations --------------------------------------------
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(loss_history, color="#7b4fa3", lw=2)
ax.set_xlabel("Iteration")
ax.set_ylabel("MSE loss (price in units of 100,000 MAD)")
ax.set_title("Implementation B: loss during training")
ax.set_yscale("log")
fig.savefig("images/impl_b_loss.png", dpi=150, bbox_inches="tight")

# --- Predicted vs actual -------------------------------------------------------
fig, ax = plt.subplots(figsize=(6, 6))
lims = [0, 2.4]
ax.plot(lims, lims, color="#7f7f7f", ls="--", label="Perfect prediction")
ax.scatter(y / 1e6, y_pred / 1e6, color="#1f77b4", label="Houses")
ax.set_xlim(lims); ax.set_ylim(lims)
ax.set_xlabel("Actual price (million MAD)")
ax.set_ylabel("Predicted price (million MAD)")
ax.set_title("Implementation B: predicted vs actual prices")
ax.legend()
fig.savefig("images/impl_b_predictions.png", dpi=150, bbox_inches="tight")

# >>> b_plane
# --- Step 12: a two-feature model (area + bedrooms) and its regression plane --
X2 = X[:, :2]                                        # keep only area and bedrooms
X2_mean, X2_std = X2.mean(axis=0), X2.std(axis=0)
X2_scaled = (X2 - X2_mean) / X2_std

w2_s, b2_s, loss2 = train(X2_scaled, y_scaled, learning_rate, n_iterations)
w2 = w2_s * PRICE_UNIT / X2_std                      # back to original units
b2 = (b2_s - np.sum(w2_s * X2_mean / X2_std)) * PRICE_UNIT
print(f"\nTwo-feature model: price = {w2[0]:,.0f} * area + {w2[1]:,.0f} * bedrooms + {b2:,.0f}")

area_grid, bed_grid = np.meshgrid(np.linspace(40, 210, 15), np.linspace(0.5, 5.5, 15))
plane = w2[0] * area_grid + w2[1] * bed_grid + b2    # predicted price at every grid point
pred2 = predict(X2, w2, b2)

fig = plt.figure(figsize=(8.5, 6.5))
ax = fig.add_subplot(111, projection="3d")
ax.plot_surface(area_grid, bed_grid, plane / 1e6, alpha=0.18, color="#e07b00", edgecolor="none")
ax.plot_wireframe(area_grid, bed_grid, plane / 1e6, rstride=2, cstride=2, color="#e07b00", lw=0.7, alpha=0.8)
ax.scatter(area, bedrooms, y / 1e6, color="#1f77b4", s=40, depthshade=False)
for a_i, b_i, y_i, p_i in zip(area, bedrooms, y, pred2):
    ax.plot([a_i, a_i], [b_i, b_i], [p_i / 1e6, y_i / 1e6], color="#c0392b", lw=1)
ax.set_xlabel("Area (m²)")
ax.set_ylabel("Bedrooms")
ax.set_zlabel("Price (million MAD)")
ax.set_title("Implementation B: regression plane learned from area and bedrooms")
ax.view_init(elev=25, azim=-120)
ax.legend(handles=[Patch(color="#e07b00", alpha=0.5, label="Regression plane (learned)"),
                   Line2D([0], [0], marker="o", color="w", markerfacecolor="#1f77b4", markersize=8, label="Actual houses"),
                   Line2D([0], [0], color="#c0392b", lw=1, label="Residuals")],
          loc="upper left")
fig.savefig("images/impl_b_plane.png", dpi=150, bbox_inches="tight")
plt.show()
