#!/usr/bin/env python3
"""
source_calibration.py -- energy calibration of Experiment_3 from an alpha source.

Experiment_3 has no calibration-standard foils. Its energy scale comes from a
mixed 148Gd + 241Am alpha source measured with the same detector and digitizer
settings. This side script (not part of rbs_analysis.py) uses the same plot
style, spectrum reader and edge fit as rbs_analysis.py:

1. Reads the run list source_calibration.txt (in this folder): the alpha lines
   of each source, the source peaks to fit and the sample edges to fit, each
   with its fit window, plot range and binning.
2. Fits every source peak with Gaussians that have a low-energy exponential
   tail (the usual shape of alpha lines in silicon). A source with several
   lines (241Am) is fitted as one group, with fixed energy spacings and
   intensities.
3. Fits the straight line E = gain*x + offset through the fitted positions
   (rbs_analysis.fit_energy_calibration; x in digitizer units, E in keV).
4. Preview of the thickness analysis: fits the Ta edge of each sample with the
   cliff function of rbs_analysis.py and converts it to energy; reports the
   edge shift between the covered sample and the blank, and the blank edge
   against K*E0 (beam, energy and angle from ../setup.txt, mass from
   mass_library.txt).

Usage
-----
    python Data/Experiment_3/calibration/source_calibration.py
    python Data/Experiment_3/calibration/source_calibration.py --show
    python Data/Experiment_3/calibration/source_calibration.py --runs other_list.txt

Outputs: Plots/Experiment_3/source_calibration_fits.png, source_calibrated_Ta_edges.png;
         Outputs/Experiment_3/source_calibration.txt
"""

import argparse
import re
import shlex
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit
from scipy.special import erfcx

HERE = Path(__file__).resolve().parent
EXP_DIR = HERE.parent                          # Data/Experiment_3
RBS_DIR = EXP_DIR.parent.parent                # repository root
sys.path.insert(0, str(RBS_DIR))
import rbs_analysis as rbs                     # noqa: E402

RUN_LIST = HERE / "source_calibration.txt"
SETUP = EXP_DIR / rbs.SETUP_FILE
PLOT_DIR = rbs.PLOT_DIR / EXP_DIR.name
OUTPUT_DIR = rbs.OUTPUT_DIR / EXP_DIR.name

# Starting values of the peak fit: sigma (bins), tail length (bins), tail fraction.
PEAK_START = (4.0, 4.0, 0.3)
FWHM_PER_SIGMA = 2.3548


# =============================================================================
# 1. Run list
# =============================================================================
RUN_OPTIONS = ("bins", "range", "rebin", "source", "target", "label")


def read_run_list(path):
    """
    source_calibration.txt -> {"lines": {source: [(E_keV, I_percent), ...]},
    "sources": [run, ...], "edges": [run, ...]}. A run is a dict with file,
    window, xlim, nbins, hist_range, rebin, source, target, label.
    """
    path = Path(path)
    out = {"lines": {}, "sources": [], "edges": []}
    section = None
    with open(path) as handle:
        for number, line in enumerate(handle, 1):
            text = line.split("#", 1)[0].strip()
            if not text:
                continue
            if text.startswith("[") and text.endswith("]"):
                section = text[1:-1].strip()
                if section not in out:
                    raise ValueError(f"{path}, line {number}: unknown section [{section}]")
                continue
            try:
                fields = shlex.split(text)
                if section == "lines":
                    source, energy, intensity = fields
                    out["lines"].setdefault(source, []).append((float(energy), float(intensity)))
                    continue
                if section is None:
                    raise ValueError("line before the first [section]")
                options = dict(f.split("=", 1) for f in fields[1:] if "=" in f)
                numbers = [float(f) for f in fields[1:] if "=" not in f]
                unknown = set(options) - set(RUN_OPTIONS)
                if unknown:
                    raise ValueError(f"unknown option(s) {sorted(unknown)}")
                if len(numbers) not in (2, 4):
                    raise ValueError("expected fit_low fit_high [plot_low plot_high]")
                file_part, _, obj = fields[0].partition(".root:")
                file = str((path.parent / (file_part + ".root")).resolve()) + ":" + obj \
                    if obj else str((path.parent / fields[0]).resolve())
                run = {
                    "file": file, "line": number,
                    "window": tuple(numbers[:2]),
                    "xlim": tuple(numbers[2:]) if len(numbers) == 4 else None,
                    "nbins": int(options["bins"]) if "bins" in options else None,
                    "hist_range": (tuple(float(v) for v in options["range"].split(":"))
                                   if "range" in options else None),
                    "rebin": int(options.get("rebin", 1)),
                    "source": options.get("source"), "target": options.get("target"),
                    "label": options.get("label"),
                }
                if section == "sources" and run["source"] is None:
                    raise ValueError("source= is required in [sources]")
                out[section].append(run)
            except ValueError as exc:
                raise ValueError(f"{path}, line {number}: {line.strip()!r}: {exc}") from exc
    for run in out["sources"]:
        if run["source"] not in out["lines"]:
            raise ValueError(f"{path}, line {run['line']}: source={run['source']} not in [lines]")
    return out


def load(run):
    return rbs.load_spectrum(run["file"], nbins=run["nbins"], hist_range=run["hist_range"],
                             rebin=run["rebin"])


# =============================================================================
# 2. Source peaks
# =============================================================================
def tailed_gaussian(x, mu, sigma, tau, eta):
    """Unit-area Gaussian + low-side exponential tail (fraction eta, length tau)."""
    gauss = np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))
    z = ((x - mu) / sigma + sigma / tau) / np.sqrt(2)
    tail = np.exp(-0.5 * ((x - mu) / sigma) ** 2) * erfcx(z) / (2 * tau)
    return (1 - eta) * gauss + eta * tail


def line_group(lines, gain, bin_width):
    """Model of a line group: positions follow the energy spacings / gain."""
    e_ref = lines[0][0]
    total = sum(i for _, i in lines)

    def model(x, area, mu, sigma, tau, eta, background):
        y = sum(i / total * tailed_gaussian(x, mu - (e_ref - e) / gain, sigma, tau, eta)
                for e, i in lines)
        return area * bin_width * y + background
    return model


def fit_peak(spectrum, lines, gain, window):
    """Fit one line group in the window; position = that of the first line."""
    x, n, dn = spectrum["channels"], spectrum["counts"], spectrum["errors"]
    sel = (x >= window[0]) & (x <= window[1])
    xs, ns, err = x[sel], n[sel], dn[sel]
    bin_width = float(np.median(np.diff(x)))
    model = line_group(lines, gain, bin_width)
    s0, t0, e0 = PEAK_START
    p0 = [ns.sum(), xs[np.argmax(ns)], s0 * bin_width, t0 * bin_width, e0, 0.1]
    bounds = ([0, window[0], 0.1 * bin_width, 0.1 * bin_width, 0, 0],
              [np.inf, window[1], np.inf, np.inf, 1, np.inf])
    p, cov = curve_fit(model, xs, ns, p0=p0, sigma=err, absolute_sigma=True,
                       bounds=bounds, maxfev=20000)
    chi2 = float(np.sum(((ns - model(xs, *p)) / err) ** 2))
    ndf = len(xs) - len(p)
    return {"params": p, "errors": np.sqrt(np.diag(cov)), "chi2": chi2, "ndf": ndf,
            "reduced_chi2": chi2 / ndf, "window": window, "model": model}


def calibrate(spectra, runs, lines):
    """
    Fit all source peaks and the calibration line. The line spacing inside a
    group depends on the gain, so the two are iterated.
    """
    def first_peak(spec, run):
        x, n = spec["channels"], spec["counts"]
        sel = (x >= run["window"][0]) & (x <= run["window"][1])
        return x[sel][np.argmax(n[sel])]

    points = [{"energy": lines[r["source"]][0][0], "x0": first_peak(s, r), "x0_err": 1.0}
              for s, r in zip(spectra, runs)]
    cal = rbs.fit_energy_calibration(points)
    for _ in range(5):
        fits = [fit_peak(s, lines[r["source"]], cal["gain"], r["window"])
                for s, r in zip(spectra, runs)]
        points = [{"name": r["source"], "energy": lines[r["source"]][0][0],
                   "x0": f["params"][1], "x0_err": f["errors"][1]} for f, r in zip(fits, runs)]
        cal = rbs.fit_energy_calibration(points)
    return fits, cal


def to_energy(cal, x, x_err=None):
    """E = gain*x + offset; with x_err also the uncertainty (calibration + x)."""
    x = np.asarray(x, float)
    e = cal["gain"] * x + cal["offset"]
    if x_err is None:
        return e
    cov = cal["covariance"]
    var = x ** 2 * cov[0, 0] + cov[1, 1] + 2 * x * cov[0, 1] + (cal["gain"] * x_err) ** 2
    return e, np.sqrt(var)


# =============================================================================
# 3. Plots (style of rbs_analysis.plot_cliff_fit)
# =============================================================================
def _panel(ax, cal, spectrum, run, curve, legend_lines, data_label="Data"):
    """Data points, red fit curve, fit results in the legend; x axis in keV."""
    low, high = run["window"]
    x = spectrum["channels"]
    if run["xlim"] is not None:
        mask = (x >= run["xlim"][0]) & (x <= run["xlim"][1])
    else:
        margin = rbs.FIT_PLOT_MARGIN * float(np.median(np.diff(x)))
        mask = (x >= low - margin) & (x <= high + margin)
    ex, y, dy = to_energy(cal, x[mask]), spectrum["counts"][mask], spectrum["errors"][mask]
    ax.errorbar(ex, y, yerr=dy, **dict(rbs.DATA_STYLE, label=data_label))
    fit_x = np.linspace(low, high, 500)
    fit_y = curve(fit_x)
    ax.plot(to_energy(cal, fit_x), fit_y, color="red", linewidth=2, zorder=5, label="Fit")
    if run["xlim"] is not None:
        ax.set_xlim(*to_energy(cal, run["xlim"]))
    ax.set_xlabel("Energy (keV)")
    ax.set_ylabel("Counts")
    ax.grid(True)
    legend = ax.legend(loc="upper right", title="\n".join(legend_lines))
    rbs._make_room_for_legend(ax, legend, np.concatenate([ex, to_energy(cal, fit_x)]),
                              np.concatenate([y + dy, fit_y]))


def _fit_lines(result):
    return [rf"$\chi^2$/ndf: {result['reduced_chi2']:.2f}",
            rf"$\chi^2$: {result['chi2']:.2f}, ndf: {result['ndf']}"]


def plot_source_fits(cal, spectra, runs, fits, show=False):
    import matplotlib.pyplot as plt
    w, h = rbs.FIGSIZE
    fig, axes = plt.subplots(1, len(runs), figsize=(w * len(runs), h), squeeze=False)
    for ax, spec, run, fit in zip(axes[0], spectra, runs, fits):
        p, e = fit["params"], fit["errors"]
        _panel(ax, cal, spec, run, lambda xx: fit["model"](xx, *p), _fit_lines(fit) + [
            rf"$x$ = {p[1]:.2f} $\pm$ {e[1]:.2f} ch",
            rf"FWHM = {FWHM_PER_SIGMA * p[2] * cal['gain']:.1f} $\pm$ "
            rf"{FWHM_PER_SIGMA * e[2] * cal['gain']:.1f} keV"])
        ax.set_title(run["label"] or run["source"])
    fig.tight_layout()
    return rbs._save(fig, PLOT_DIR / "source_calibration_fits.png", show)


def plot_edges(cal, spectra, runs, results, show=False):
    import matplotlib.pyplot as plt
    w, h = rbs.FIGSIZE
    fig, axes = plt.subplots(1, len(runs), figsize=(w * len(runs), h), squeeze=False)
    for ax, spec, run, res in zip(axes[0], spectra, runs, results):
        p, e = res["params"], res["errors"]
        e_edge, e_err = to_energy(cal, p[1], e[1])
        _panel(ax, cal, spec, run, lambda xx: rbs.cliff_function(xx, *p), _fit_lines(res) + [
            rf"$E_\mathrm{{edge}}$ = {e_edge:.1f} $\pm$ {e_err:.1f} keV",
            rf"$\sigma$ = {p[2] * cal['gain']:.1f} $\pm$ {e[2] * cal['gain']:.1f} keV"],
            data_label=run["label"] or Path(run["file"].split(":")[0]).stem)
    fig.tight_layout()
    return rbs._save(fig, PLOT_DIR / "source_calibrated_Ta_edges.png", show)


# =============================================================================
# 4. Main
# =============================================================================
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", default=str(RUN_LIST), help="run list (default: %(default)s)")
    parser.add_argument("--show", action="store_true", help="show the plots on screen")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    import matplotlib
    if not args.show:
        matplotlib.use("Agg")
    rbs.set_plot_style()
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    run_list = read_run_list(args.runs)
    lines = run_list["lines"]
    src_runs = run_list["sources"]
    src_spectra = [load(r) for r in src_runs]
    fits, cal = calibrate(src_spectra, src_runs, lines)

    report = []
    out = report.append
    out(f"Energy calibration of {EXP_DIR.name} from alpha-source peaks ({Path(args.runs).name})")
    out("x in digitizer units (Energy branch), E in keV.\n")
    for run, fit in zip(src_runs, fits):
        p, e = fit["params"], fit["errors"]
        out(f"{run['source']:>6}: x({lines[run['source']][0][0]:.2f} keV) = {p[1]:.2f} ± {e[1]:.2f}, "
            f"sigma = {p[2]:.2f} ± {e[2]:.2f}, tail fraction {p[4]:.2f}, tail length {p[3]:.1f}, "
            f"chi2/ndf = {fit['chi2']:.1f}/{fit['ndf']}  (window {run['window'][0]:g}-{run['window'][1]:g})")
    out(f"\ngain   = {cal['gain']:.5f} ± {cal['gain_err']:.5f} keV per digitizer unit")
    out(f"offset = {cal['offset']:.2f} ± {cal['offset_err']:.2f} keV   (corr {cal['correlation']:+.3f}, "
        f"chi2/ndf = {cal['chi2']:.2f}/{cal['ndf']})")
    plot_source_fits(cal, src_spectra, src_runs, fits, args.show)

    # Edges of the samples
    edge_runs = run_list["edges"]
    if edge_runs:
        setup = rbs.read_setup(SETUP)
        library = rbs.read_mass_library()
        m1 = rbs.beam_mass(setup["beam"], library) if setup else None
        if setup and setup["energy"] and setup["angle"]:
            out(f"\nBeam {setup['beam']}, E0 = {setup['energy'] * 1000:g} keV, "
                f"angle {setup['angle']:g} deg ({SETUP.name})")
        out("Edges (cliff fit of rbs_analysis.py):")
        edge_spectra = [load(r) for r in edge_runs]
        results, edges = [], []
        for run, spec in zip(edge_runs, edge_spectra):
            res = rbs.fit_cliff(spec, run["window"])
            results.append(res)
            x0, x0e = res["params"][1], res["errors"][1]
            e_edge, e_err = to_energy(cal, x0, x0e)
            edges.append((x0, x0e))
            name = re.sub(r"\$\^\{(\w+)\}\$", r"\1", run["label"] or run["file"])
            text = (f"  {name}: x0 = {x0:.2f} ± {x0e:.2f} -> E = {e_edge:.1f} ± {e_err:.1f} keV, "
                    f"sigma = {res['params'][2] * cal['gain']:.1f} keV, "
                    f"chi2/ndf = {res['chi2']:.1f}/{res['ndf']}")
            target = rbs.run_target(run, library)
            if target and m1 and setup["energy"] and setup["angle"]:
                ke0 = rbs.kinematic_factor(m1, target["mass"], setup["angle"]) * setup["energy"] * 1000
                text += f", K*E0({target['label']}) - E = {ke0 - e_edge:.1f} ± {e_err:.1f} keV"
            out(text)
        if len(edges) == 2:
            (x1, s1), (x2, s2) = edges
            shift = cal["gain"] * (x2 - x1)
            shift_err = np.hypot(cal["gain"] * np.hypot(s1, s2), cal["gain_err"] * (x2 - x1))
            out(f"\nEdge shift (second - first edge in the run list): {shift:.1f} ± {shift_err:.1f} keV")
            out("For a covered sample and its blank this is the energy lost in the layer (in and")
            out("out); as a difference of two edges it does not depend on the calibration offset.")
        plot_edges(cal, edge_spectra, edge_runs, results, args.show)

    text = "\n".join(report) + "\n"
    print(text)
    path = OUTPUT_DIR / "source_calibration.txt"
    path.write_text(f"# {rbs._provenance()}\n" + text)
    print(f"Results: {rbs._relative(path)}")
    print(f"Plots:   {rbs._relative(PLOT_DIR / 'source_calibration_fits.png')}, "
          f"{rbs._relative(PLOT_DIR / 'source_calibrated_Ta_edges.png')}")


if __name__ == "__main__":
    main(sys.argv[1:])
