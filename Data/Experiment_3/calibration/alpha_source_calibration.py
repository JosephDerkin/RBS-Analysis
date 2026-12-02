#!/usr/bin/env python3
"""
alpha_source_calibration.py -- one-off energy calibration for Experiment_3.

Experiment_3 has no calibration-standard foils. Its energy scale comes from a
mixed 148Gd + 241Am alpha source measured with the same detector and
digitizer settings (calibration/run36.root, tree Data_R, branch Energy).

1. Fits the 148Gd line (single) and the 241Am line group (three lines with
   fixed relative intensities and energy spacings) with Gaussians that have
   a low-energy exponential tail, the usual shape of alpha lines in silicon.
2. Puts a line E = gain * x + offset through the two fitted positions
   (x in digitizer units of the Energy branch, E in keV).
3. Preview of the thickness analysis: converts the sample runs to energy,
   marks the surface-edge energies K*E0 of the elements present, and fits
   the Ta edge with the cliff function of rbs_analysis.py. run33 is the 13C
   layer on Ta, run35 the blank Ta substrate. On the covered substrate the
   Ta edge lies below that of the blank by the energy the alphas lose in the
   layer on the way in and out; the blank's edge, compared with K*E0, checks
   the calibration and the beam energy.

Not part of rbs_analysis.py: alpha-source calibration (peak fitting) is a
side route for this data set only. Run from anywhere:

    python Data/Experiment_3/calibration/alpha_source_calibration.py

Outputs: Plots/Experiment_3/alpha_*.png, Outputs/Experiment_3/alpha_source_calibration.txt
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit
from scipy.special import erfcx

HERE = Path(__file__).resolve().parent
EXP = HERE.parent                      # Data/Experiment_3
ROOT = EXP.parent.parent               # repository root
sys.path.insert(0, str(ROOT))
import rbs_analysis as rbs             # noqa: E402

BRANCH = "Data_R/Energy"
SOURCE_RUN = HERE / "run36.root"
SAMPLE_RUNS = {"run33": "13C on Ta", "run35": "blank Ta"}   # samples/<run>.root
PLOT_DIR = ROOT / "Plots" / "Experiment_3"
OUT_DIR = ROOT / "Outputs" / "Experiment_3"

# Alpha energies (keV) and intensities (%), ENSDF / DDEP recommended values.
GD148 = [(3182.69, 100.0)]
AM241 = [(5485.56, 84.8), (5442.80, 13.1), (5388.23, 1.66)]

# Beam and geometry of Experiment_3 (setup.txt)
E0_KEV, ANGLE = 1987.0, 136.0
MASS_HE4 = 4.002602
EDGES = {"Ta": 180.94788, "O": 15.994915, "13C": 13.003355, "12C": 12.000000}

BIN = 2                                # digitizer units per bin for the source fits


# ---------------------------------------------------------------- line shape
def tailed_gaussian(x, mu, sigma, tau, eta):
    """Unit-area Gaussian + low-side exponential tail (fraction eta, length tau)."""
    gauss = np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
    z = ((x - mu) / sigma + sigma / tau) / np.sqrt(2)
    tail = np.exp(-0.5 * ((x - mu) / sigma) ** 2) * erfcx(z) / (2 * tau)
    return (1 - eta) * gauss + eta * tail


def line_group(lines, gain):
    """Model for a group of lines; positions follow the energy spacing / gain."""
    e_ref = lines[0][0]
    total = sum(i for _, i in lines)

    def model(x, area, mu, sigma, tau, eta, bkg):
        y = sum(i / total * tailed_gaussian(x, mu - (e_ref - e) / gain, sigma, tau, eta)
                for e, i in lines)
        return area * BIN * y + bkg
    return model


def fit_group(x, n, lines, gain, window):
    sel = (x >= window[0]) & (x <= window[1])
    xs, ns = x[sel], n[sel]
    model = line_group(lines, gain)
    mu0 = xs[np.argmax(ns)]
    p0 = [ns.sum(), mu0, 8.0, 15.0, 0.3, 0.1]
    bounds = ([0, window[0], 1, 1, 0, 0], [np.inf, window[1], 50, 200, 1, np.inf])
    err = np.sqrt(np.maximum(ns, 1))
    p, cov = curve_fit(model, xs, ns, p0=p0, sigma=err, absolute_sigma=True,
                       bounds=bounds, maxfev=20000)
    chi2 = float(np.sum(((ns - model(xs, *p)) / err) ** 2))
    return {"p": p, "err": np.sqrt(np.diag(cov)), "chi2": chi2, "ndf": len(xs) - len(p),
            "x": xs, "n": ns, "model": model}


def kinematic_factor(m2):
    return rbs.kinematic_factor(MASS_HE4, m2, ANGLE)


# ---------------------------------------------------------------- main
def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rbs.set_plot_style()
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    src = rbs.load_spectrum(f"{SOURCE_RUN}:{BRANCH}", nbins=32768 // BIN, hist_range=(0, 32768))
    x, n = src["channels"], src["counts"]

    # starting gain from the peak maxima, then iterate (the Am line spacing depends on it)
    def peak_max(lo, hi):
        s = (x >= lo) & (x <= hi)
        return x[s][np.argmax(n[s])]
    x_gd, x_am = peak_max(2000, 2400), peak_max(3500, 4000)
    gain = (AM241[0][0] - GD148[0][0]) / (x_am - x_gd)
    for _ in range(5):
        gd = fit_group(x, n, GD148, gain, (x_gd - 80, x_gd + 40))
        am = fit_group(x, n, AM241, gain, (x_am - 120, x_am + 50))
        (mg, sg), (ma, sa) = (gd["p"][1], gd["err"][1]), (am["p"][1], am["err"][1])
        gain = (AM241[0][0] - GD148[0][0]) / (ma - mg)
    offset = GD148[0][0] - gain * mg
    # uncertainties from the two fitted positions (line energies: <0.15 keV, neglected)
    dg_dmg = gain / (ma - mg)
    dg_dma = -gain / (ma - mg)
    gain_err = np.hypot(dg_dmg * sg, dg_dma * sa)
    db_dmg = -gain - mg * dg_dmg
    db_dma = -mg * dg_dma
    offset_err = np.hypot(db_dmg * sg, db_dma * sa)
    cov_gb = dg_dmg * db_dmg * sg ** 2 + dg_dma * db_dma * sa ** 2

    def to_energy(ch, ch_err=0.0):
        e = gain * ch + offset
        var = (ch * gain_err) ** 2 + offset_err ** 2 + 2 * ch * cov_gb + (gain * ch_err) ** 2
        return e, np.sqrt(var)

    lines = []
    out = lines.append
    out("Experiment_3 energy calibration from a mixed 148Gd + 241Am alpha source (run36)")
    out(f"Energy branch binned {BIN} digitizer units per bin; x below in digitizer units.\n")
    for name, f, grp in (("148Gd", gd, GD148), ("241Am", am, AM241)):
        p, e = f["p"], f["err"]
        out(f"{name}: x({grp[0][0]:.2f} keV) = {p[1]:.2f} ± {e[1]:.2f}, sigma = {p[2]:.2f} ± {e[2]:.2f}, "
            f"tail fraction {p[4]:.2f}, tail length {p[3]:.1f}, chi2/ndf = {f['chi2']:.1f}/{f['ndf']}")
    out(f"\ngain   = {gain:.5f} ± {gain_err:.5f} keV per digitizer unit")
    out(f"offset = {offset:.2f} ± {offset_err:.2f} keV   (corr {cov_gb / (gain_err * offset_err):+.3f})")
    out(f"resolution (Gd line): FWHM = {2.3548 * gd['p'][2] * gain:.1f} keV")

    # ------------------------------------------------ figure: source fits
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, f, title in ((axes[0], gd, "148Gd 3182.69 keV"), (axes[1], am, "241Am 5485.56 keV group")):
        ax.errorbar(f["x"], f["n"], yerr=np.sqrt(np.maximum(f["n"], 1)), fmt="o", ms=3, label="run36")
        xf = np.linspace(f["x"][0], f["x"][-1], 600)
        ax.plot(xf, f["model"](xf, *f["p"]), label="fit")
        ax.axvline(f["p"][1], ls="--", lw=1, color="gray")
        ax.set_xlabel("Energy branch (digitizer units)")
        ax.set_ylabel(f"counts / {BIN} units")
        ax.set_title(f"{title}: x = {f['p'][1]:.2f} ± {f['err'][1]:.2f}")
        ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "alpha_source_fits.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------ preview: samples in energy
    out(f"\nSurface-edge energies K*E0 (4He, E0 = {E0_KEV:g} keV, {ANGLE:g} deg) and their x:")
    edge_e = {}
    for el, m2 in EDGES.items():
        k = kinematic_factor(m2)
        edge_e[el] = k * E0_KEV
        out(f"  {el:>4}: K = {k:.5f}, K*E0 = {k * E0_KEV:8.1f} keV, x = {(k * E0_KEV - offset) / gain:7.1f}")
    out("  (these lie below the Gd line: the calibration is extrapolated down to them)")

    out("\nTa edge of the samples (cliff fit, 8 digitizer units per bin):")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x_ta = (edge_e["Ta"] - offset) / gain
    edge = {}
    for stem, what in SAMPLE_RUNS.items():
        run = EXP / "samples" / f"{stem}.root"
        spec = rbs.load_spectrum(f"{run}:{BRANCH}", nbins=32768 // 8, hist_range=(0, 32768),
                                 name=stem)
        win = rbs.find_edge_window(spec, (x_ta - 200, x_ta + 100))
        res = rbs.fit_cliff(spec, win)
        x0, x0e = res["params"][1], res["errors"][1]
        e_edge, e_err = to_energy(x0, x0e)
        edge[stem] = (x0, x0e)
        out(f"  {run.stem} ({what}): x0 = {x0:.2f} ± {x0e:.2f}  ->  E = {e_edge:.1f} ± {e_err:.1f} keV, "
            f"K*E0 - E = {edge_e['Ta'] - e_edge:.1f} ± {e_err:.1f} keV, "
            f"sigma = {res['params'][2] * gain:.1f} keV, chi2/ndf = {res['chi2']:.1f}/{res['ndf']}")
        energy = gain * spec["channels"] + offset
        ax.step(energy, spec["counts"], where="mid", label=f"{stem} ({what})")
    for el, e in edge_e.items():
        ax.axvline(e, ls="--", lw=1, color="gray")
        ax.text(e, ax.get_ylim()[1] * 0.95, f" {el}", rotation=90, va="top", fontsize=9)
    ax.set_xlim(0, E0_KEV * 1.02)
    ax.set_xlabel("energy (keV), alpha-source calibration")
    ax.set_ylabel("counts / 8 units")
    ax.set_title("Experiment_3: 13C on Ta and blank Ta")
    ax.legend(loc="center left")
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "alpha_calibrated_samples.png", dpi=150)
    plt.close(fig)

    (xc, xce), (xb, xbe) = edge["run33"], edge["run35"]
    shift = gain * (xb - xc)
    shift_err = np.hypot(gain * np.hypot(xce, xbe), gain_err * (xb - xc))
    out(f"\nTa-edge shift, blank (run35) - covered (run33): {shift:.1f} ± {shift_err:.1f} keV")
    out("This is the energy lost in the 13C layer (in and out), the input to the thickness")
    out("determination (not done here). As a difference of two edges it does not depend on")
    out("the calibration offset, nor (to first order) on the beam energy. The blank's edge")
    out("against K*E0 checks the calibration and the nominal beam energy together.")
    text = "\n".join(lines) + "\n"
    print(text)
    (OUT_DIR / "alpha_source_calibration.txt").write_text(f"# {rbs._provenance()}\n" + text)
    print(f"Plots: {PLOT_DIR}/alpha_source_fits.png, alpha_calibrated_samples.png")


if __name__ == "__main__":
    main()
