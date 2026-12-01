"""Illustration of the cliff function (Docs/fig_cliff_function.png).

Run with the same python as rbs_analysis.py:  python make_method_figure.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import rbs_analysis as rbs  # noqa: E402

rbs.set_plot_style()
scale, x0, sigma, alpha, background = 1.0, 0.0, 1.0, -0.12, 0.02
x = np.linspace(-6, 5, 1000)

# Un-broadened spectrum: sloped plateau that stops at x0.
sharp = np.where(x <= x0, scale * (1 + alpha * (x - x0)), 0.0) + background
smeared = rbs.cliff_function(x, scale, x0, sigma, alpha, background)
x_inf = x0 + alpha * sigma ** 2

fig, ax = plt.subplots()
ax.plot(x, sharp, color="gray", linestyle="--", linewidth=1.5,
        label=r"Sharp edge: $A[1+\alpha(x-x_0)]\,\Theta(x_0-x)+B$")
ax.plot(x, smeared, color="red", linewidth=2, label=r"Cliff function $N(x)$")
# Gaussian response, drawn at the edge for scale.
g = 0.35 * np.exp(-0.5 * ((x - x0) / sigma) ** 2)
ax.fill_between(x, background, background + g, color="#0072B2", alpha=0.25,
                label=r"Gaussian response ($\pm\sigma$ marked)")
one_sigma = 0.35 * np.exp(-0.5) + background   # height of the Gaussian at +-sigma
ax.annotate("", xy=(x0 - sigma, one_sigma), xytext=(x0 + sigma, one_sigma),
            arrowprops=dict(arrowstyle="<->", color="#0072B2", lw=1.5))
ax.axvline(x0, color="black", linestyle=":", linewidth=2)
ax.text(x0 + 0.1, 1.2, r"$x_0$")
ax.plot([x_inf], [rbs.cliff_function(x_inf, scale, x0, sigma, alpha, background)],
        "o", color="black", markersize=6,
        label=r"Inflection point $x_0+\alpha\sigma^2$")
ax.set_xlabel(r"$(x - x_0)/\sigma$")
ax.set_ylabel(r"Counts / $A$")
ax.set_ylim(-0.05, 1.9)
ax.grid(True)
ax.legend(loc="upper right")
fig.savefig(HERE / "fig_cliff_function.png", dpi=200, bbox_inches="tight")
print("wrote", HERE / "fig_cliff_function.png")


# ---------------------------------------------------------------------------
# Schematic spectra for the target types (fig_target_types.png).
# Energies in units of E0; heights only qualitative (Rutherford ~ Z^2/E^2).
# ---------------------------------------------------------------------------
def K(m2, m1=4.0026, theta=np.radians(168.0)):
    return ((m1 * np.cos(theta) + np.sqrt(m2 ** 2 - m1 ** 2 * np.sin(theta) ** 2)) / (m1 + m2)) ** 2


def smear(y, e, width=0.008):
    de = e[1] - e[0]
    g = np.exp(-0.5 * (np.arange(-60, 61) * de / width) ** 2)
    return np.convolve(y, g / g.sum(), mode="same")


def layer(e, e_high, e_low, z):
    """Yield of one element between e_low and e_high (1/E^2 shape, height ~ Z^2)."""
    inside = (e <= e_high) & (e >= e_low)
    return np.where(inside, z ** 2 / np.maximum(e, 0.05) ** 2, 0.0)


e = np.linspace(0.0, 1.05, 2000)
K_heavy, K_light, K_mid = K(197.0), K(28.0), K(12.0)
cases = [
    ("(a) Thick (stopping) heavy target",
     [(layer(e, K_heavy, 0.0, 79), "heavy element")]),
    ("(b) Heavy film on a light substrate",
     [(layer(e, K_heavy, K_heavy - 0.10, 79), "film"),
      (layer(e, K_light - 0.05, 0.0, 14), "substrate")]),
    ("(c) Light film on a heavy substrate",
     [(layer(e, K_mid, K_mid - 0.06, 6), "film"),
      (layer(e, K_heavy - 0.07, 0.0, 79), "substrate")]),
    ("(d) Self-supporting (transmission) foil",
     [(layer(e, K_heavy, K_heavy - 0.10, 79), "foil")]),
]
fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), sharex=True)
colors = {"substrate": "#0072B2"}       # everything else: orange
for ax, (title, parts) in zip(axes.flat, cases):
    total = np.zeros_like(e)
    for y, label in sorted(parts, key=lambda p: p[1] != "substrate"):  # substrate first
        ys = smear(y, e)
        total += ys
        ax.fill_between(e, 0, ys, color=colors.get(label, "#D55E00"), alpha=0.45, label=label)
    ax.plot(e, total, color="black", linewidth=1.5)
    ax.set_yscale("log")
    ax.set_ylim(30, 3e5)
    ax.set_title(title, fontsize=rbs.FONT_SIZE + 1)
    ax.grid(True)
    ax.legend(loc="upper left")
    for k_val, name in ((K_heavy, r"$K_\mathrm{heavy}E_0$"), (K_light, r"$K_\mathrm{light}E_0$")):
        if title.startswith("(b)") or name.startswith(r"$K_\mathrm{heavy}"):
            ax.axvline(k_val, color="gray", linestyle=":", linewidth=1)
    if title.startswith("(c)"):
        ax.axvline(K_mid, color="gray", linestyle=":", linewidth=1)
for ax in axes[1]:
    ax.set_xlabel(r"Detected energy $E/E_0$")
for ax in axes[:, 0]:
    ax.set_ylabel("Counts (schematic)")
fig.tight_layout()
fig.savefig(HERE / "fig_target_types.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("wrote", HERE / "fig_target_types.png")


# ---------------------------------------------------------------------------
# Au film on a substrate (Experiment 1, run_1) vs. self-supporting Au foil
# (Experiment 2, run008), log scale (fig_au_comparison.png).
# ---------------------------------------------------------------------------
data = HERE.parent / "Data"
panels = [
    (data / "Experiment_1" / "run_1.txt", (0, 350), 1, "Au film on a substrate (run_1)"),
    (data / "Experiment_2" / "run008.txt", (0, 3000), 8, "Self-supporting Au foil (run008, 8 channels per bin)"),
]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
for ax, (path, xlim, rebin, title) in zip(axes, panels):
    spec = rbs.load_spectrum(path, rebin=rebin)
    m = (spec["channels"] >= xlim[0]) & (spec["channels"] <= xlim[1]) & (spec["counts"] > 0)
    ax.errorbar(spec["channels"][m], spec["counts"][m], yerr=spec["errors"][m], **rbs.DATA_STYLE)
    ax.set_yscale("log")
    ax.set_xlim(*xlim)
    ax.set_title(title)
    ax.set_xlabel("Channel")
    ax.set_ylabel("Counts")
    ax.grid(True)
fig.tight_layout()
fig.savefig(HERE / "fig_au_comparison.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("wrote", HERE / "fig_au_comparison.png")
