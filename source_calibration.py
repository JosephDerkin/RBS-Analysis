"""
source_calibration.py -- energy calibration from alpha-source peaks, for rbs_analysis.py.

Not run on its own: rbs_analysis.py calls calibrate() for an experiment whose
folder holds a sources.txt (instead of calibrating from target edges).

sources.txt has two sections:
  [lines]    source   energy_keV   intensity_%     (alpha lines of each source;
             the first line of a source is the one its fitted position refers to)
  [sources]  file   fit_low fit_high   [plot_low plot_high]   [options]
             as in runs.txt; options source=NAME (required), bins=N,
             range=LOW:HIGH, rebin=N, label="..." (plot title; LaTeX allowed)

Each peak is fitted with Gaussians that have a low-energy exponential tail (the
usual shape of alpha lines in silicon); a source with several lines (241Am) is
fitted as one group with fixed energy spacings and intensities. The line
E = gain*x + offset through the fitted positions is fitted with
rbs_analysis.fit_energy_calibration, iterated with the peak fits (the spacing
of a line group in x depends on the gain).
"""

import shlex
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit
from scipy.special import erfcx

SOURCES_FILE = "sources.txt"
RUN_OPTIONS = ("bins", "range", "rebin", "source", "label")
PEAK_START = (4.0, 4.0, 0.3)     # sigma (bins), tail length (bins), tail fraction
FWHM_PER_SIGMA = 2.3548
ITERATIONS = 5


# =============================================================================
# 1. Run list
# =============================================================================
def read_sources(path):
    """sources.txt -> {"lines": {source: [(E_keV, I_percent), ...]}, "runs": [run, ...]}."""
    path = Path(path)
    out = {"lines": {}, "runs": []}
    section = None
    with open(path) as handle:
        for number, line in enumerate(handle, 1):
            text = line.split("#", 1)[0].strip()
            if not text:
                continue
            if text.startswith("[") and text.endswith("]"):
                section = text[1:-1].strip()
                if section not in ("lines", "sources"):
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
                if "source" not in options:
                    raise ValueError("source= is required")
                out["runs"].append({
                    "file": path.parent / fields[0], "line": number,
                    "window": tuple(numbers[:2]),
                    "xlim": tuple(numbers[2:]) if len(numbers) == 4 else None,
                    "nbins": int(options["bins"]) if "bins" in options else None,
                    "hist_range": (tuple(float(v) for v in options["range"].split(":"))
                                   if "range" in options else None),
                    "rebin": int(options.get("rebin", 1)),
                    "source": options["source"], "label": options.get("label"),
                })
            except ValueError as exc:
                raise ValueError(f"{path}, line {number}: {line.strip()!r}: {exc}") from exc
    for run in out["runs"]:
        if run["source"] not in out["lines"]:
            raise ValueError(f"{path}, line {run['line']}: source={run['source']} not in [lines]")
    if len({out["lines"][r["source"]][0][0] for r in out["runs"]}) < 2:
        raise ValueError(f"{path}: needs peaks of at least two different energies")
    return out


# =============================================================================
# 2. Peak fits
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


def to_energy(cal, x, x_err=None):
    """E = gain*x + offset; with x_err also its uncertainty (calibration + x)."""
    x = np.asarray(x, float)
    e = cal["gain"] * x + cal["offset"]
    if x_err is None:
        return e
    cov = cal["covariance"]
    var = x ** 2 * cov[0, 0] + cov[1, 1] + 2 * x * cov[0, 1] + (cal["gain"] * x_err) ** 2
    return e, np.sqrt(var)


# =============================================================================
# 3. Plot (style of rbs_analysis.plot_cliff_fit) and report
# =============================================================================
def plot_fits(rbs, cal, spectra, runs, fits, path, show=False):
    import matplotlib.pyplot as plt
    w, h = rbs.FIGSIZE
    fig, axes = plt.subplots(1, len(runs), figsize=(w * len(runs), h), squeeze=False)
    for ax, spec, run, fit in zip(axes[0], spectra, runs, fits):
        p, e = fit["params"], fit["errors"]
        low, high = run["window"]
        x = spec["channels"]
        if run["xlim"] is not None:
            mask = (x >= run["xlim"][0]) & (x <= run["xlim"][1])
        else:
            margin = rbs.FIT_PLOT_MARGIN * float(np.median(np.diff(x)))
            mask = (x >= low - margin) & (x <= high + margin)
        ex, y, dy = to_energy(cal, x[mask]), spec["counts"][mask], spec["errors"][mask]
        ax.errorbar(ex, y, yerr=dy, **rbs.DATA_STYLE)
        fit_x = np.linspace(low, high, 500)
        fit_y = fit["model"](fit_x, *p)
        ax.plot(to_energy(cal, fit_x), fit_y, color="red", linewidth=2, zorder=5, label="Fit")
        if run["xlim"] is not None:
            ax.set_xlim(*to_energy(cal, run["xlim"]))
        ax.set_title(run["label"] or run["source"])
        ax.set_xlabel("Energy (keV)")
        ax.set_ylabel("Counts")
        ax.grid(True)
        legend = ax.legend(loc="upper right", title="\n".join([
            rf"$\chi^2$/ndf: {fit['reduced_chi2']:.2f}",
            rf"$\chi^2$: {fit['chi2']:.2f}, ndf: {fit['ndf']}",
            rf"$x$ = {p[1]:.2f} $\pm$ {e[1]:.2f} ch",
            rf"FWHM = {FWHM_PER_SIGMA * p[2] * cal['gain']:.1f} $\pm$ "
            rf"{FWHM_PER_SIGMA * e[2] * cal['gain']:.1f} keV"]))
        rbs._make_room_for_legend(ax, legend, np.concatenate([ex, to_energy(cal, fit_x)]),
                                  np.concatenate([y + dy, fit_y]))
    fig.tight_layout()
    return rbs._save(fig, path, show)


def calibrate(rbs, sources_path, plot_dir, output_dir, show=False):
    """
    Fit the source peaks listed in sources.txt and the calibration line.
    Writes Plots/<exp>/source_calibration.png and Outputs/<exp>/source_calibration.txt;
    returns the calibration (gain, offset, covariance, ... as fit_energy_calibration).
    """
    listing = read_sources(sources_path)
    lines, runs = listing["lines"], listing["runs"]
    spectra = [rbs.load_spectrum(r["file"], nbins=r["nbins"], hist_range=r["hist_range"],
                                 rebin=r["rebin"]) for r in runs]

    def peak_max(spec, run):
        x, n = spec["channels"], spec["counts"]
        sel = (x >= run["window"][0]) & (x <= run["window"][1])
        return x[sel][np.argmax(n[sel])]

    cal = rbs.fit_energy_calibration(
        [{"energy": lines[r["source"]][0][0], "x0": peak_max(s, r), "x0_err": 1.0}
         for s, r in zip(spectra, runs)])
    for _ in range(ITERATIONS):
        fits = [fit_peak(s, lines[r["source"]], cal["gain"], r["window"])
                for s, r in zip(spectra, runs)]
        cal = rbs.fit_energy_calibration(
            [{"name": r["source"], "energy": lines[r["source"]][0][0],
              "x0": f["params"][1], "x0_err": f["errors"][1]} for f, r in zip(fits, runs)])
    cal["method"] = f"alpha source ({Path(sources_path).name})"

    report = [f"Energy calibration from alpha-source peaks ({rbs._relative(sources_path)})",
              "x in units of the spectrum (here digitizer units), E in keV.", ""]
    for run, fit in zip(runs, fits):
        p, e = fit["params"], fit["errors"]
        report.append(
            f"{run['source']:>6}: x({lines[run['source']][0][0]:.2f} keV) = {p[1]:.2f} ± {e[1]:.2f}, "
            f"sigma = {p[2]:.2f} ± {e[2]:.2f}, tail fraction {p[4]:.2f}, tail length {p[3]:.1f}, "
            f"chi2/ndf = {fit['chi2']:.1f}/{fit['ndf']}  (window {run['window'][0]:g}-{run['window'][1]:g})")
    report += ["",
               f"gain   = {cal['gain']:.5f} ± {cal['gain_err']:.5f} keV per unit",
               f"offset = {cal['offset']:.2f} ± {cal['offset_err']:.2f} keV   "
               f"(corr {cal['correlation']:+.3f}, chi2/ndf = {cal['chi2']:.2f}/{cal['ndf']})"]
    output_dir.mkdir(parents=True, exist_ok=True)
    text_path = output_dir / "source_calibration.txt"
    text_path.write_text(f"# {rbs._provenance()}\n" + "\n".join(report) + "\n")
    plot_path = plot_fits(rbs, cal, spectra, runs, fits, plot_dir / "source_calibration.png", show)
    print("Energy calibration (alpha source):")
    print(f"   gain = {cal['gain']:.5f} ± {cal['gain_err']:.5f} keV/ch, "
          f"offset = {cal['offset']:.2f} ± {cal['offset_err']:.2f} keV "
          f"({len(runs)} peaks)")
    print(f"   {rbs._relative(text_path)}\n   {rbs._relative(plot_path)}\n")
    return cal
