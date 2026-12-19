"""
simple_linear_regression.py
---------------------------
Implementation A: simple linear regression (one feature) trained with
batch gradient descent, using only Python, NumPy and Matplotlib.

Run it from the repository root:

    python scripts/simple_linear_regression.py

Outputs (written to images/):
    impl_a_fit.png   - data and the learned regression line
    impl_a_loss.png  - MSE loss at every iteration
"""

# >>> a_setup
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

Path("images").mkdir(exist_ok=True)   # figures are saved here

# >>> a_data
# --- Step 1: create a small synthetic dataset -------------------------------
# Units are chosen so the numbers stay small (see the README for why):
#   x = area in units of 100 m²        (0.5 means 50 m²)
#   y = price in units of 100,000 MAD  (2.5 means 250,000 MAD)
rng = np.random.default_rng(42)         # fixed seed -> same data every run
m = 30                                  # number of houses (training samples)

x = rng.uniform(0.5, 2.0, m)            # shape (30,)  one feature
true_weight, true_bias = 2.0, 0.5       # the "hidden truth" used to generate data
y = true_weight * x + true_bias + rng.normal(0, 0.15, m)   # add some noise

print("x shape:", x.shape, "| y shape:", y.shape)

# >>> a_functions
# --- Step 3: prediction  ->  y_hat = w * x + b ------------------------------
def predict(x, weight, bias):
    return weight * x + bias


# --- Step 4: loss  ->  MSE = (1/m) * sum((y_hat - y)^2) ----------------------
def compute_loss(y, y_pred):
    return np.mean((y_pred - y) ** 2)


# --- Step 5: gradients of the MSE with respect to w and b -------------------
#   dL/dw = (2/m) * sum((y_hat - y) * x)
#   dL/db = (2/m) * sum( y_hat - y     )
def compute_gradients(x, y, weight, bias):
    m = len(x)
    y_pred = predict(x, weight, bias)
    error = y_pred - y                       # (y_hat - y) for every house
    dw = (2 / m) * np.sum(error * x)
    db = (2 / m) * np.sum(error)
    return dw, db

# >>> a_gradcheck
# Sanity check: compare our formula with a numerical estimate of the slope.
# (Nudge w a tiny bit and see how much the loss really changes.)
w_test, b_test, eps = 0.7, 0.3, 1e-6
dw, db = compute_gradients(x, y, w_test, b_test)
dw_numeric = (compute_loss(y, predict(x, w_test + eps, b_test))
              - compute_loss(y, predict(x, w_test - eps, b_test))) / (2 * eps)
db_numeric = (compute_loss(y, predict(x, w_test, b_test + eps))
              - compute_loss(y, predict(x, w_test, b_test - eps))) / (2 * eps)
print(f"dL/dw: formula = {dw:.6f}, numerical = {dw_numeric:.6f}")
print(f"dL/db: formula = {db:.6f}, numerical = {db_numeric:.6f}")
assert np.isclose(dw, dw_numeric, rtol=1e-4) and np.isclose(db, db_numeric, rtol=1e-4)

# >>> a_train
# --- Steps 2, 6 and 7: initialise, update, repeat -----------------------------
def train(x, y, learning_rate, n_iterations):
    weight, bias = 0.0, 0.0                  # Step 2: start from zero
    loss_history = []

    for i in range(n_iterations):
        loss_history.append(compute_loss(y, predict(x, weight, bias)))

        dw, db = compute_gradients(x, y, weight, bias)   # gradients at current (w, b)
        weight = weight - learning_rate * dw             # w_new = w_old - alpha * dL/dw
        bias = bias - learning_rate * db                 # b_new = b_old - alpha * dL/db

    loss_history.append(compute_loss(y, predict(x, weight, bias)))   # loss after last update
    return weight, bias, loss_history


learning_rate = 0.1
n_iterations = 1000
weight, bias, loss_history = train(x, y, learning_rate, n_iterations)

print(f"\nLearned weight: {weight:.4f}   (true value used to make the data: {true_weight})")
print(f"Learned bias:   {bias:.4f}   (true value used to make the data: {true_bias})")
print(f"Loss at start: {loss_history[0]:.4f}  ->  loss at end: {loss_history[-1]:.4f}")
assert loss_history[-1] < loss_history[0]

# A cross-check using NumPy's built-in straight-line fit (a least-squares solver):
w_check, b_check = np.polyfit(x, y, 1)
print(f"np.polyfit check: weight = {w_check:.4f}, bias = {b_check:.4f}")

# >>> a_plots
# --- Step 8: the learned regression line ------------------------------------
fig, ax = plt.subplots(figsize=(7, 4.5))
x_line = np.linspace(0.4, 2.1, 100)
ax.scatter(x, y, color="#1f77b4", label="Training data")
ax.plot(x_line, predict(x_line, weight, bias), color="#e07b00", lw=2.5,
        label=f"Learned line: y_hat = {weight:.2f}x + {bias:.2f}")
ax.set_xlabel("Area (units of 100 m²)")
ax.set_ylabel("Price (units of 100,000 MAD)")
ax.set_title("Implementation A: line learned by gradient descent")
ax.legend()
fig.savefig("images/impl_a_fit.png", dpi=150, bbox_inches="tight")

# --- Step 9: the loss over iterations ---------------------------------------
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(loss_history, color="#7b4fa3", lw=2)
ax.set_xlabel("Iteration")
ax.set_ylabel("MSE loss")
ax.set_title("Implementation A: loss during training")
ax.set_yscale("log")
fig.savefig("images/impl_a_loss.png", dpi=150, bbox_inches="tight")
plt.show()
