"""
generate_figures.py
-------------------
Reproduces every concept figure used in the README (sections 3-13).

Run it from anywhere:

    python scripts/generate_figures.py

Figures are written to the images/ folder next to the scripts/ folder.
Only NumPy and Matplotlib are required.
"""

from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")  # draw to files only, no window needed
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

IMAGES = Path(__file__).resolve().parent.parent / "images"
IMAGES.mkdir(exist_ok=True)

# A small, consistent colour palette (colour-blind friendly)
BLUE = "#1f77b4"    # data points
ORANGE = "#e07b00"  # model / candidate lines
GREEN = "#2a9d4b"   # best / minimum
RED = "#c0392b"     # errors / residuals
GREY = "#7f7f7f"
PURPLE = "#7b4fa3"

plt.rcParams.update({
    "figure.dpi": 100,
    "savefig.dpi": 150,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 10,
})


def save(fig, name):
    path = IMAGES / name
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", path.relative_to(IMAGES.parent))


# ---------------------------------------------------------------------------
# Shared dataset (used in sections 3-6): five houses
# ---------------------------------------------------------------------------
# >>> fig_data
area = np.array([50, 80, 100, 120, 150], dtype=float)                 # m^2
price = np.array([160_000, 200_000, 250_000, 310_000, 330_000], dtype=float)  # MAD

W0, B0 = 2000.0, 50_000.0   # the model from the README: 2,000 MAD/m^2 + 50,000 MAD


# >>> end
def fmt_mad(x, _pos=None):
    return f"{x/1000:,.0f}k"


# ---------------------------------------------------------------------------
# Figure 01 - the regression line
# ---------------------------------------------------------------------------
def fig01_regression_line():
    fig, ax = plt.subplots(figsize=(7, 4.5))
    xs = np.linspace(0, 170, 100)
    ax.plot(xs, W0 * xs + B0, color=ORANGE, lw=2.5, label=r"Model: $\hat{y} = 2000x + 50000$")
    ax.scatter(area, price, color=BLUE, s=60, zorder=3, label="Actual houses (training data)")
    # highlight the prediction for 100 m^2
    ax.plot([100, 100], [0, 250_000], color=GREY, ls="--", lw=1)
    ax.plot([0, 100], [250_000, 250_000], color=GREY, ls="--", lw=1)
    ax.scatter([100], [250_000], color=ORANGE, s=90, zorder=4, edgecolor="black")
    ax.annotate("Prediction for 100 m²:\n250,000 MAD", (100, 250_000),
                xytext=(18, 330_000), arrowprops=dict(arrowstyle="->", color=GREY))
    ax.annotate("Bias b = 50,000\n(value at x = 0)", (0, 50_000),
                xytext=(10, 110_000), arrowprops=dict(arrowstyle="->", color=GREY))
    ax.set_xlim(0, 170)
    ax.set_ylim(0, 420_000)
    ax.yaxis.set_major_formatter(fmt_mad)
    ax.set_xlabel("House area x (m²)")
    ax.set_ylabel("House price (thousand MAD)")
    ax.set_title("A linear regression model is a straight line")
    ax.legend(loc="lower right")
    save(fig, "01_regression_line.png")


# ---------------------------------------------------------------------------
# Figure 02 - effect of weight and bias
# ---------------------------------------------------------------------------
def fig02_weight_and_bias():
    xs = np.linspace(0, 150, 100)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)

    for w, c in [(1000, BLUE), (2000, ORANGE), (3000, GREEN)]:
        a1.plot(xs, w * xs + 50_000, color=c, lw=2.2, label=f"w = {w:,}")
    a1.set_title("Changing the weight w changes the slope\n(b fixed at 50,000)")
    a1.set_xlabel("House area x (m²)")
    a1.set_ylabel("Predicted price (thousand MAD)")
    a1.yaxis.set_major_formatter(fmt_mad)
    a1.legend(title="Weight (MAD per m²)")

    for b, c in [(0, BLUE), (50_000, ORANGE), (150_000, GREEN)]:
        a2.plot(xs, 2000 * xs + b, color=c, lw=2.2, label=f"b = {b:,}")
    a2.set_title("Changing the bias b shifts the line up or down\n(w fixed at 2,000)")
    a2.set_xlabel("House area x (m²)")
    a2.legend(title="Bias (MAD)")
    save(fig, "02_weight_and_bias.png")


# ---------------------------------------------------------------------------
# Figure 03 - residuals as vertical distances
# ---------------------------------------------------------------------------
def fig03_residuals():
    pred = W0 * area + B0
    res = price - pred
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    xs = np.linspace(30, 170, 100)
    ax.plot(xs, W0 * xs + B0, color=ORANGE, lw=2.3, label=r"Prediction line $\hat{y}=2000x+50000$")
    for xi, yi, pi, ri in zip(area, price, pred, res):
        ax.plot([xi, xi], [pi, yi], color=RED, lw=2.5, zorder=2)
        label = f"e = {ri/1000:+.0f}k" if ri != 0 else "e = 0"
        ax.annotate(label, (xi, (yi + pi) / 2), xytext=(6, 0), textcoords="offset points",
                    color=RED, va="center", fontsize=9)
    ax.scatter(area, price, color=BLUE, s=60, zorder=3, label="Actual price y")
    ax.scatter(area, pred, color=ORANGE, s=40, zorder=3, marker="s", label=r"Predicted price $\hat{y}$")
    ax.plot([], [], color=RED, lw=2.5, label=r"Residual $e = y - \hat{y}$")
    ax.yaxis.set_major_formatter(fmt_mad)
    ax.set_xlabel("House area x (m²)")
    ax.set_ylabel("Price (thousand MAD)")
    ax.set_title("Residuals are the vertical gaps between actual and predicted values")
    ax.legend(loc="upper left")
    save(fig, "03_residuals.png")


# ---------------------------------------------------------------------------
# Figure 04 - residuals cancel, squared residuals do not
# ---------------------------------------------------------------------------
def fig04_residuals_vs_squared():
    res = price - (W0 * area + B0)
    labels = [f"{int(a)} m²" for a in area]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    colors = [GREEN if r > 0 else RED if r < 0 else GREY for r in res]
    a1.bar(labels, res / 1000, color=colors)
    a1.axhline(0, color="black", lw=0.8)
    a1.set_title(f"Raw residuals (sum = {res.sum():,.0f})\npositive and negative errors cancel out")
    a1.set_ylabel("Residual (thousand MAD)")
    a1.set_xlabel("House")

    sq = res ** 2
    a2.bar(labels, sq / 1e6, color=PURPLE)
    a2.set_title(f"Squared residuals (SSE = {sq.sum():,.0f})\nno cancellation, big errors count more")
    a2.set_ylabel("Squared error (million MAD²)")
    a2.set_xlabel("House")
    save(fig, "04_residuals_vs_squared.png")


# ---------------------------------------------------------------------------
# Figure 05 - candidate lines and their SSE
# ---------------------------------------------------------------------------
# >>> sec6_helpers
def best_fit():
    """Closed-form least-squares fit for ONE feature (used only to draw the best line)."""
    w = np.sum((area - area.mean()) * (price - price.mean())) / np.sum((area - area.mean()) ** 2)
    b = price.mean() - w * area.mean()
    return w, b


def sse(w, b):
    return float(np.sum((price - (w * area + b)) ** 2))


# >>> sec6_plot
def fig05_candidate_lines():
    w_best, b_best = best_fit()
    lines = [
        ("Line A: w=2000, b=50000", 2000, 50_000, ORANGE),
        ("Line B: w=1500, b=100000", 1500, 100_000, PURPLE),
        ("Line C: w=3000, b=0", 3000, 0, RED),
        (f"Best line: w={w_best:,.0f}, b={b_best:,.0f}", w_best, b_best, GREEN),
    ]
    xs = np.linspace(30, 170, 100)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8), gridspec_kw={"width_ratios": [1.5, 1]})
    a1.scatter(area, price, color=BLUE, s=60, zorder=4, label="Actual houses")
    for name, w, b, c in lines:
        lw = 3 if c == GREEN else 1.8
        a1.plot(xs, w * xs + b, color=c, lw=lw, label=f"{name}")
    a1.set_ylim(100_000, 480_000)
    a1.yaxis.set_major_formatter(fmt_mad)
    a1.set_xlabel("House area x (m²)")
    a1.set_ylabel("Price (thousand MAD)")
    a1.set_title("Different lines, different predictions")
    a1.legend(fontsize=8, loc="upper left")

    names = ["A", "B", "C", "Best"]
    vals = [sse(w, b) / 1e9 for _, w, b, _ in lines]
    bars = a2.bar(names, vals, color=[c for *_, c in lines])
    for bar, v in zip(bars, vals):
        a2.text(bar.get_x() + bar.get_width() / 2, v + 0.3, f"{v:.2f}", ha="center")
    a2.set_ylabel("SSE (billion MAD²)")
    a2.set_title("Total squared error of each line\n(lower is better)")
    a2.set_ylim(0, max(vals) * 1.12)
    save(fig, "05_candidate_lines.png")


# >>> end
# ---------------------------------------------------------------------------
# Figure 06 - cost as a function of w (b fixed)
# ---------------------------------------------------------------------------
def fig06_cost_curve():
    w_best, b_best = best_fit()
    ws = np.linspace(0, 4000, 300)
    costs = np.array([sse(w, b_best) for w in ws]) / 1e9
    fig, ax = plt.subplots(figsize=(7, 4.3))
    ax.plot(ws, costs, color=PURPLE, lw=2.5)
    ax.scatter([w_best], [sse(w_best, b_best) / 1e9], color=GREEN, s=90, zorder=3,
               label=f"Minimum at w ≈ {w_best:,.0f}")
    for w, c in [(1000, ORANGE), (3000, RED)]:
        ax.scatter([w], [sse(w, b_best) / 1e9], color=c, s=60, zorder=3)
    ax.set_xlabel("Weight w (MAD per m²)")
    ax.set_ylabel("SSE (billion MAD²)")
    ax.set_title(f"SSE as a function of w (bias fixed at b = {b_best:,.0f})\nA bowl-shaped curve with one lowest point")
    ax.legend()
    save(fig, "06_cost_curve.png")


# ---------------------------------------------------------------------------
# Figure 07 - the sign of the derivative
# ---------------------------------------------------------------------------
def fig07_derivative_sign():
    L = lambda w: (w - 4) ** 2
    dL = lambda w: 2 * (w - 4)
    ws = np.linspace(-1, 11, 300)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot(ws, L(ws), color="black", lw=2.2, label=r"$L(w)=(w-4)^2$")
    notes = {
        8: ("slope = +8\n(loss rises to the right)", RED, dict(xytext=(7.7, 19), ha="right")),
        1: ("slope = -6\n(loss rises to the left)", BLUE, dict(xytext=(1.3, 15), ha="left")),
        4: ("slope = 0\n(flat: the bottom)", GREEN, dict(xytext=(4, 9), ha="center")),
    }
    for w0, (txt, c, kw) in notes.items():
        xs = np.linspace(w0 - 2, w0 + 2, 10)
        ax.plot(xs, L(w0) + dL(w0) * (xs - w0), color=c, lw=2, ls="--")
        ax.scatter([w0], [L(w0)], color=c, s=70, zorder=3)
        ax.annotate(txt, (w0, L(w0)), color=c, arrowprops=dict(arrowstyle="-", color=c, lw=0.8), **kw)
    ax.set_ylim(-3, 40)
    ax.set_xlabel("Weight w")
    ax.set_ylabel("Loss L(w)")
    ax.set_title("The derivative is the slope of the curve at a point")
    ax.legend(loc="upper center")
    save(fig, "07_derivative_sign.png")


# ---------------------------------------------------------------------------
# Figure 08 - gradient descent steps on L(w) = (w-4)^2
# ---------------------------------------------------------------------------
# >>> sec9_gd_path
def gd_path(w0, alpha, steps):
    ws = [w0]
    for _ in range(steps):
        ws.append(ws[-1] - alpha * 2 * (ws[-1] - 4))
    return np.array(ws)


# >>> sec9_plot
def fig08_gd_steps():
    L = lambda w: (w - 4) ** 2
    path = gd_path(10.0, 0.1, 10)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.3, 1]})
    ws = np.linspace(0, 11, 300)
    a1.plot(ws, L(ws), color="black", lw=2, label=r"$L(w)=(w-4)^2$")
    a1.plot(path, L(path), color=ORANGE, lw=1, alpha=0.6)
    a1.scatter(path, L(path), color=ORANGE, s=45, zorder=3, label="Gradient descent positions")
    a1.scatter([path[0]], [L(path[0])], color=RED, s=110, zorder=4, label="Start: w = 10")
    a1.scatter([4], [0], color=GREEN, marker="*", s=260, zorder=4, label="Minimum: w = 4")
    for i in range(3):
        a1.annotate(f"w{i}", (path[i], L(path[i])), xytext=(6, 8), textcoords="offset points")
    a1.set_xlabel("Weight w")
    a1.set_ylabel("Loss L(w)")
    a1.set_title("Each step moves downhill, and the steps shrink")
    a1.legend()

    a2.plot(range(len(path)), L(path), marker="o", color=ORANGE)
    a2.set_xlabel("Iteration")
    a2.set_ylabel("Loss L(w)")
    a2.set_title("The loss decreases at every iteration")
    save(fig, "08_gd_steps.png")


# >>> end
# ---------------------------------------------------------------------------
# Figure 09 - learning rates
# ---------------------------------------------------------------------------
def fig09_learning_rates():
    L = lambda w: (w - 4) ** 2
    cases = [
        (0.01, "Too small (α = 0.01)\nconverges very slowly", BLUE, 10),
        (0.1, "Appropriate (α = 0.1)\nsmooth convergence", GREEN, 10),
        (0.9, "Too large (α = 0.9)\noscillates around the minimum", ORANGE, 10),
        (1.1, "Far too large (α = 1.1)\ndiverges", RED, 6),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7), gridspec_kw={"height_ratios": [1.25, 1]})
    for col, (alpha, title, color, n) in enumerate(cases):
        path = gd_path(10.0, alpha, n)
        ax = axes[0, col]
        ws = np.linspace(-12, 22, 400) if alpha > 1 else np.linspace(-2, 11, 300)
        ax.plot(ws, L(ws), color="black", lw=1.8)
        ax.plot(path, L(path), color=color, lw=1, alpha=0.7)
        ax.scatter(path, L(path), color=color, s=35, zorder=3)
        ax.scatter([10], [L(10)], color="black", s=60, zorder=4)
        ax.scatter([4], [0], color=GREEN, marker="*", s=200, zorder=4)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("w")
        if col == 0:
            ax.set_ylabel("Loss L(w)")
        if alpha > 1:
            ax.set_ylim(-5, 400)
        else:
            ax.set_ylim(-3, 45)
        bx = axes[1, col]
        hist = gd_path(10.0, alpha, 30)
        bx.plot(range(len(hist)), L(hist), color=color, marker="o", ms=3)
        bx.set_xlabel("Iteration")
        if col == 0:
            bx.set_ylabel("Loss (same scale below)")
        if alpha > 1:
            bx.set_yscale("log")
            bx.set_ylabel("Loss (log scale)")
        else:
            bx.set_ylim(-3, 40)
    fig.suptitle("Effect of the learning rate on gradient descent for L(w) = (w - 4)², starting at w = 10",
                 fontsize=12, y=1.0)
    fig.tight_layout()
    save(fig, "09_learning_rates.png")


# ---------------------------------------------------------------------------
# Figure 10 - loss surface L(w, b) with the gradient
# ---------------------------------------------------------------------------
def fig10_loss_surface():
    # Same five houses, in friendlier units: x = area / 10 (tens of m²), y = price / 100,000
    x = area / 10.0
    y = price / 100_000.0

    def mse(w, b):
        return np.mean((w * x[:, None, None] + b - y[:, None, None]) ** 2, axis=0)

    wg, bg = np.meshgrid(np.linspace(-0.1, 0.45, 220), np.linspace(-1.0, 2.2, 220))
    Z = mse(wg, bg)
    w_opt = np.sum((x - x.mean()) * (y - y.mean())) / np.sum((x - x.mean()) ** 2)
    b_opt = y.mean() - w_opt * x.mean()

    w0, b0 = 0.05, 0.2
    pred = w0 * x + b0
    gw = 2 * np.mean((pred - y) * x)
    gb = 2 * np.mean(pred - y)

    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    cs = ax.contour(wg, bg, Z, levels=[0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 4, 8], cmap="viridis")
    ax.clabel(cs, inline=True, fontsize=8, fmt="%.2g")
    ax.scatter([w_opt], [b_opt], color=GREEN, marker="*", s=260, zorder=4, label="Minimum of the loss")
    ax.scatter([w0], [b0], color=RED, s=80, zorder=4, label="Current parameters (w, b)")
    # arrow of the negative gradient (scaled for display)
    s = 0.0028
    ax.annotate("", xy=(w0 - s * gw, b0 - s * gb), xytext=(w0, b0),
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=2.5))
    ax.text(w0 + 0.01, b0 - 0.38, "negative gradient:\nthe steepest way downhill", color=ORANGE, fontsize=9)
    ax.set_xlabel("weight w")
    ax.set_ylabel("bias b")
    ax.set_title("Loss surface of the five-house dataset: contour lines of MSE(w, b)\n"
                 "(x = area in tens of m², y = price in 100,000 MAD)")
    ax.legend(loc="upper right")
    ax.grid(False)
    save(fig, "10_loss_surface.png")
    print(f"   gradient at (w,b)=({w0},{b0}): dL/dw={gw:.3f}, dL/db={gb:.3f}; minimum at w={w_opt:.4f}, b={b_opt:.4f}")


# ---------------------------------------------------------------------------
# Multiple regression: illustrative model from README section 12
# ---------------------------------------------------------------------------
WEIGHTS = np.array([8000.0, 40_000.0, 25_000.0])  # MAD per m2, per bedroom, per bathroom
BIAS = 100_000.0


def fig11_house_predictions():
    houses = [(80, 2, 1), (120, 3, 2), (120, 2, 1), (150, 4, 3), (60, 1, 1)]
    labels = [f"H{i+1}\n{a} m², {b} bd, {c} ba" for i, (a, b, c) in enumerate(houses)]
    X = np.array(houses, dtype=float)
    contrib = X * WEIGHTS
    totals = contrib.sum(axis=1) + BIAS

    fig, ax = plt.subplots(figsize=(9, 5))
    bottom = np.zeros(len(houses))
    parts = [("Bias", np.full(len(houses), BIAS), GREY),
             ("Area", contrib[:, 0], BLUE),
             ("Bedrooms", contrib[:, 1], ORANGE),
             ("Bathrooms", contrib[:, 2], GREEN)]
    for name, vals, c in parts:
        ax.bar(labels, vals / 1000, bottom=bottom / 1000, color=c, label=name)
        bottom += vals
    for i, t in enumerate(totals):
        ax.text(i, t / 1000 + 20, f"{t:,.0f}", ha="center", fontweight="bold")
    ax.set_ylabel("Predicted price (thousand MAD)")
    ax.set_title("Same model, different houses: each prediction is a stack of contributions")
    ax.set_ylim(0, max(totals) / 1000 * 1.12)
    ax.legend(loc="upper left")
    save(fig, "11_house_predictions.png")


def fig12_feature_contributions():
    names = ["Bias", "Area\n8,000 × 120", "Bedrooms\n40,000 × 3", "Bathrooms\n25,000 × 2", "Prediction"]
    vals = [BIAS, 8000 * 120, 40_000 * 3, 25_000 * 2]
    total = sum(vals)
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bottom = 0
    colors = [GREY, BLUE, ORANGE, GREEN]
    for i, (v, c) in enumerate(zip(vals, colors)):
        ax.bar(i, v / 1000, bottom=bottom / 1000, color=c)
        ax.text(i, (bottom + v / 2) / 1000, f"{v:,.0f}", ha="center", va="center", color="white", fontweight="bold")
        bottom += v
    ax.bar(4, total / 1000, color=PURPLE)
    ax.text(4, total / 2000, f"{total:,.0f}", ha="center", va="center", color="white", fontweight="bold")
    ax.set_xticks(range(5))
    ax.set_xticklabels(names)
    ax.set_ylabel("MAD (thousands)")
    ax.set_title("How one prediction is built: 120 m², 3 bedrooms, 2 bathrooms")
    save(fig, "12_feature_contributions.png")


def fig13_regression_plane():
    rng = np.random.default_rng(3)
    n = 16
    a = rng.uniform(60, 200, n)
    bed = np.clip(np.round(a / 60 + rng.normal(0, 1.1, n)), 1, 5)
    # bathrooms held constant at 2 for this picture
    y = WEIGHTS[0] * a + WEIGHTS[1] * bed + WEIGHTS[2] * 2 + BIAS + rng.normal(0, 45_000, n)

    ag, bg = np.meshgrid(np.linspace(50, 210, 20), np.linspace(0.5, 5.5, 20))
    plane = WEIGHTS[0] * ag + WEIGHTS[1] * bg + WEIGHTS[2] * 2 + BIAS

    fig = plt.figure(figsize=(8.5, 6.5))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(ag, bg, plane / 1e6, alpha=0.18, color=ORANGE, edgecolor="none")
    ax.plot_wireframe(ag, bg, plane / 1e6, rstride=3, cstride=3, color=ORANGE, lw=0.7, alpha=0.8)
    ax.scatter(a, bed, y / 1e6, color=BLUE, s=45, depthshade=False)
    pred = WEIGHTS[0] * a + WEIGHTS[1] * bed + WEIGHTS[2] * 2 + BIAS
    for xi, bi, yi, pi in zip(a, bed, y, pred):
        ax.plot([xi, xi], [bi, bi], [pi / 1e6, yi / 1e6], color=RED, lw=1)
    ax.set_xlabel("Area (m²)")
    ax.set_ylabel("Bedrooms")
    ax.set_zlabel("Price (million MAD)")
    ax.set_title("With two features the model is a plane\n(bathrooms held constant at 2)")
    ax.view_init(elev=25, azim=-120)
    ax.legend(handles=[Patch(color=ORANGE, alpha=0.5, label="Regression plane (model)"),
                       Line2D([0], [0], marker="o", color="w", markerfacecolor=BLUE, markersize=8, label="Actual houses"),
                       Line2D([0], [0], color=RED, lw=1, label="Residuals")],
              loc="upper left")
    save(fig, "13_regression_plane.png")


if __name__ == "__main__":
    fig01_regression_line()
    fig02_weight_and_bias()
    fig03_residuals()
    fig04_residuals_vs_squared()
    fig05_candidate_lines()
    fig06_cost_curve()
    fig07_derivative_sign()
    fig08_gd_steps()
    fig09_learning_rates()
    fig10_loss_surface()
    fig11_house_predictions()
    fig12_feature_contributions()
    fig13_regression_plane()
    print("done")
