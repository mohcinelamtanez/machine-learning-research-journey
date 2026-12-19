"""
verify_numbers.py
-----------------
Re-computes every worked example and every exercise answer in the README and
checks it against the value printed there. If a number in the README were ever
edited by mistake, this script would fail.

    python scripts/verify_numbers.py
"""

import numpy as np

checks = 0


def check(name, got, expected, tol=1e-9):
    """Compare a computed value with the value written in the README."""
    global checks
    got, expected = np.asarray(got, dtype=float), np.asarray(expected, dtype=float)
    assert np.allclose(got, expected, rtol=tol, atol=tol), f"MISMATCH in {name}: got {got}, README says {expected}"
    checks += 1


# --- Section 3: first prediction -----------------------------------------------
check("sec3 prediction", 2000 * 100 + 50_000, 250_000)

# --- Sections 4 and 5: residuals, SSE, MSE -------------------------------------
area = np.array([50, 80, 100, 120, 150], dtype=float)
price = np.array([160_000, 200_000, 250_000, 310_000, 330_000], dtype=float)
pred = 2000 * area + 50_000
res = price - pred
check("sec4 predictions", pred, [150_000, 210_000, 250_000, 290_000, 350_000])
check("sec4 residuals", res, [10_000, -10_000, 0, 20_000, -20_000])
check("sec5 sum of residuals", res.sum(), 0)
check("sec5 squared residuals", res ** 2, [1e8, 1e8, 0, 4e8, 4e8])
check("sec5 SSE", (res ** 2).sum(), 1_000_000_000)
check("sec5 MSE", (res ** 2).mean(), 200_000_000)

# --- Section 6: candidate lines -----------------------------------------------
def sse(w, b):
    return np.sum((price - (w * area + b)) ** 2)

check("sec6 line B predictions", 1500 * area + 100_000, [175_000, 220_000, 250_000, 280_000, 325_000])
check("sec6 line B SSE", sse(1500, 100_000), 1_550_000_000)
check("sec6 line C SSE", sse(3000, 0), 21_100_000_000)
w_best = np.sum((area - area.mean()) * (price - price.mean())) / np.sum((area - area.mean()) ** 2)
b_best = price.mean() - w_best * area.mean()
check("sec6 best w", w_best, 1844.83, tol=1e-5)
check("sec6 best b", b_best, 65517.24, tol=1e-5)
check("sec6 best SSE", sse(w_best, b_best), 860_344_828, tol=1e-8)
assert sse(w_best, b_best) < min(sse(2000, 50_000), sse(1500, 100_000), sse(3000, 0))

# --- Sections 7 and 8: derivative feel and update rule --------------------------
L = lambda w: (w - 4) ** 2
check("sec7 L(8.001)", L(8.001), 16.008001)
check("sec8 update from 8", 8 - 0.1 * 2 * (8 - 4), 7.2)
check("sec8 update from 1", 1 - 0.1 * 2 * (1 - 4), 1.6)

# --- Section 9: first iterations ------------------------------------------------
w = 10.0
expected_rows = [(12, 8.8, 23.04), (9.6, 7.84, 14.7456), (7.68, 7.072, 9.437184)]
for k, (d, w_new, loss) in enumerate(expected_rows, start=1):
    deriv = 2 * (w - 4)
    w = w - 0.1 * deriv
    check(f"sec9 iteration {k}", [deriv, w, L(w)], [d, w_new, loss])

# --- Section 10: effect of the learning rate ------------------------------------
for alpha, factor in [(0.01, 0.98), (0.1, 0.8), (0.9, -0.8), (1.1, -1.2)]:
    w = 10.0
    for _ in range(5):
        w = w - alpha * 2 * (w - 4)
    check(f"sec10 alpha={alpha}", w - 4, 6 * factor ** 5)

# --- Section 11: gradient at (w, b) = (0.05, 0.2) -------------------------------
x = np.array([5, 8, 10, 12, 15], dtype=float)
y = np.array([1.6, 2.0, 2.5, 3.1, 3.3])
err = (0.05 * x + 0.2) - y
check("sec11 errors", err, [-1.15, -1.40, -1.80, -2.30, -2.35])
check("sec11 sums", [np.sum(err * x), np.sum(err)], [-97.8, -9.0])
check("sec11 gradient", [2 / 5 * np.sum(err * x), 2 / 5 * np.sum(err)], [-39.12, -3.60])

# --- Section 12: multiple linear regression --------------------------------------
W = np.array([8000, 40_000, 25_000], dtype=float)
B = 100_000.0
check("sec12 contributions", W * np.array([120, 3, 2]), [960_000, 120_000, 50_000])
check("sec12 prediction", W @ np.array([120, 3, 2]) + B, 1_230_000)
check("sec12 one-at-a-time", [W @ np.array(h) + B for h in [(130, 3, 2), (120, 4, 2), (120, 3, 3)]],
      [1_310_000, 1_270_000, 1_255_000])
houses = [(80, 2, 1), (120, 3, 2), (120, 2, 1), (150, 4, 3), (60, 1, 1)]
check("sec12 five houses", [W @ np.array(h) + B for h in houses],
      [845_000, 1_230_000, 1_165_000, 1_535_000, 645_000])

# --- Section 14: one complete iteration -------------------------------------------
X = np.array([[8, 2, 1], [12, 3, 2], [12, 2, 1], [15, 4, 3]], dtype=float)
yy = np.array([8.5, 12.5, 11.5, 15.5])
w_vec, b_val, alpha, m = np.zeros(3), 0.0, 0.001, 4
p0 = X @ w_vec + b_val
check("sec14 MSE before", np.mean((p0 - yy) ** 2), 150.25)
gw = (2 / m) * ((p0 - yy) @ X)
gb = (2 / m) * np.sum(p0 - yy)
check("sec14 gradients", np.append(gw, gb), [-294.25, -69.75, -45.75, -24.0])
w_vec, b_val = w_vec - alpha * gw, b_val - alpha * gb
check("sec14 new parameters", np.append(w_vec, b_val), [0.29425, 0.06975, 0.04575, 0.024])
p1 = X @ w_vec + b_val
check("sec14 new predictions", p1, [2.56325, 3.85575, 3.74025, 4.854])
check("sec14 MSE after", np.mean((p1 - yy) ** 2), 70.879773671875)
assert np.mean((p1 - yy) ** 2) < np.mean((p0 - yy) ** 2)

# --- Section 15: matrix example -----------------------------------------------------
X3 = np.array([[80, 2, 1], [120, 3, 2], [150, 4, 3]], dtype=float)
check("sec15 Xw", X3 @ W, [745_000, 1_130_000, 1_435_000])
check("sec15 Xw + b", X3 @ W + B, [845_000, 1_230_000, 1_535_000])
assert (X3 @ W).shape == (3,)

# --- Exercises (solutions in section 18) --------------------------------------------
check("ex1", [3000 * 85 + 20_000, 3000 * 120 + 20_000], [275_000, 380_000])
check("ex2", [310_000 - 290_000, 180_000 - 195_000, 250_000 - 250_000], [20_000, -15_000, 0])

a3 = np.array([60, 90, 110, 140], dtype=float)
y3 = np.array([175_000, 225_000, 270_000, 320_000], dtype=float)
p3 = 2000 * a3 + 50_000
r3 = y3 - p3
check("ex3 predictions", p3, [170_000, 230_000, 270_000, 330_000])
check("ex3 residuals", r3, [5_000, -5_000, 0, -10_000])
check("ex3 sum residuals", r3.sum(), -10_000)
check("ex3 SSE", (r3 ** 2).sum(), 150_000_000)
check("ex4 MSE", (r3 ** 2).mean(), 37_500_000)
r8 = np.concatenate([r3, r3])
check("ex4 duplicated SSE and MSE", [(r8 ** 2).sum(), (r8 ** 2).mean()], [300_000_000, 37_500_000])

w = 8.0
out = []
for _ in range(2):
    w = w - 0.25 * 2 * (w - 3)
    out += [w, (w - 3) ** 2]
check("ex5", out, [5.5, 6.25, 4.25, 1.5625])

for alpha, expected in [(0.1, [7, 6.2, 5.56]), (0.5, [3, 3, 3]), (1.1, [-3, 10.2, -5.64])]:
    w, got = 8.0, []
    for _ in range(3):
        w = w - alpha * 2 * (w - 3)
        got.append(w)
    check(f"ex6 alpha={alpha}", got, expected)

check("ex7", [W @ np.array([90, 2, 1]) + B, W @ np.array([90, 3, 1]) + B], [925_000, 965_000])
check("ex8", np.array([1.5, 0.8, 2.0, 0.5]) - 0.05 * np.array([-12.0, 4.0, -2.5, 6.0]), [2.1, 0.6, 2.125, 0.2])

print(f"All {checks} checks passed: the README numbers match the computed values.")
