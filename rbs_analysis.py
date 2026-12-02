#!/usr/bin/env python3
"""
rbs_analysis.py -- general-purpose Rutherford Backscattering (RBS) spectrum tool.

1. Reads RBS spectra from histogram text files or ROOT files (histograms or
   event-by-event data). Runs are listed per experiment in
   Data/<experiment>/runs.txt; plots and results go to Plots/<experiment>/
   and Outputs/<experiment>/.
2. Plots every spectrum as-is: data points with statistical error bars
   (Plots/<run>.png).
3. Fits the backscattering edge ("cliff") with a Gaussian-broadened, linearly
   sloped step and reports
     x0     edge position (channel)
     sigma  Gaussian width = energy resolution at the edge (channel)
   with their uncertainties, chi^2 and ndf.
4. Writes the fit plots (Plots/<run>_fitted.png) and the results
   (Outputs/cliff_fit_results.csv, Outputs/cliff_fit_summary.txt).
5. Energy calibration: with the beam, beam energy and scattering angle of an
   experiment (Data/<experiment>/setup.txt) and the target of each run
   (target=<id> from mass_library.txt), every fitted edge x0 is paired with
   its energy K*E0 and a straight line E = gain*x0 + offset is fitted
   (Plots/energy_calibration.png, Outputs/energy_calibration.txt/.csv).
   Missing information is asked for in the terminal; without it the
   calibration is skipped with a message saying what is missing.
   An experiment folder with a sources.txt is calibrated instead from
   alpha-source peaks (source_calibration.py, called from here).
6. Run roles: every run in runs.txt is a calibration run (role=calibration,
   the default) or a sample run (role=thickness). Sample runs are fitted and
   plotted like any other but never enter the energy calibration. Within an
   experiment folder, calibration runs are kept in calibration/ and sample
   runs in samples/.
7. Layer thickness (draft): for a thickness run with layer=<composition>, the
   shift of the backing edge below that of its blank run (blank=<name>), or
   below K*E0, is converted into the areal density of the layer by
   integrating the energy loss on the way in and out (stopping powers:
   stopping.py, SRIM-2013 protons scaled to 4He). Results:
   Outputs/<experiment>/thickness.txt.

The fit function and the meaning of every reported number are described in
Docs/RBS_cliff_fit_method.pdf.

Usage
-----
    python rbs_analysis.py                     # every Data/<experiment>/runs.txt
    python rbs_analysis.py Data/Experiment_1/run_1.txt --window 296 330
    python rbs_analysis.py Data/Experiment_1/run_*.txt --auto --xlim 0 350
    python rbs_analysis.py "spectrum.root:dir/hist" --rebin 8 --auto        # ROOT TH1
    python rbs_analysis.py "events.root:tree/branch[4]" --nbins 8192 --range 0 30000 --auto
    python rbs_analysis.py --help

Or from python / a notebook:
    import rbs_analysis as rbs
    spec = rbs.load_spectrum("Data/Experiment_1/run_1.txt")
    result = rbs.fit_cliff(spec, window=(296, 330))
    rbs.plot_cliff_fit(spec, result)
"""

import argparse
import csv
import math
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import optimize
from scipy.special import erf

import source_calibration
import stopping

# Folder layout, relative to the folder that holds this script.
RBS_DIR = Path(__file__).resolve().parent
DATA_DIR = RBS_DIR / "Data"
PLOT_DIR = RBS_DIR / "Plots"
OUTPUT_DIR = RBS_DIR / "Outputs"
MASS_LIBRARY = RBS_DIR / "mass_library.txt"   # beam and target masses
SETUP_FILE = "setup.txt"                      # beam, energy, angle; one per experiment folder
DEFAULT_BEAM = "4He"

# Error assigned to an empty channel.
ZERO_COUNT_ERROR = 1.14

# Automatic window: an edge must drop by at least this fraction of the
# steepest drop in the search range.
EDGE_MIN_FRACTION = 0.3

# Bins shown on each side of the fit window in the fit plot.
FIT_PLOT_MARGIN = 8


# =============================================================================
# Plot style
# =============================================================================
FONT_SIZE = 12                 # tick labels, legend
LABEL_SIZE = FONT_SIZE + 4     # axis labels
FIGSIZE = (8.0, 6.0)           # inches

# Data points with statistical error bars, used for every spectrum.
DATA_STYLE = dict(fmt="o", color="black", ecolor="black", markersize=2,
                  capsize=2, elinewidth=0.8, label="Data")


def set_plot_style():
    """matplotlib defaults with STIX (Times-like) fonts and the sizes above."""
    import matplotlib as mpl

    mpl.rcdefaults()
    mpl.rcParams.update({
        "figure.figsize": FIGSIZE,
        "font.size": FONT_SIZE,
        "axes.titlesize": LABEL_SIZE,
        "axes.labelsize": LABEL_SIZE,
        "xtick.labelsize": FONT_SIZE,
        "ytick.labelsize": FONT_SIZE,
        "legend.fontsize": FONT_SIZE,
        "legend.title_fontsize": FONT_SIZE,
        "legend.framealpha": 1.0,      # opaque legend box
        "grid.alpha": 0.5,
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
    })


# =============================================================================
# 1. Reading spectra
# =============================================================================
def _poisson_errors(counts):
    """sqrt(N), and ZERO_COUNT_ERROR for empty channels."""
    errors = np.sqrt(np.clip(counts, 0.0, None))
    errors[counts <= 0] = ZERO_COUNT_ERROR
    return errors


def _bin_edges_from_centers(centers):
    """Bin edges for (nearly) uniformly spaced bin centres."""
    centers = np.asarray(centers, dtype=float)
    if centers.size < 2:
        raise ValueError("a spectrum needs at least two channels")
    half = 0.5 * np.diff(centers)
    return np.concatenate(([centers[0] - half[0]],
                           centers[:-1] + half,
                           [centers[-1] + half[-1]]))


def load_text_histogram(path):
    """
    Read a histogram text file. Columns are separated by spaces, tabs or
    commas; '#' starts a comment and non-numeric header lines are skipped.
        counts                     (channel = 0, 1, 2, ...)
        channel  counts
        channel  counts  error
    """
    rows = []
    with open(path) as handle:
        for line in handle:
            line = line.split("#", 1)[0].replace(",", " ").strip()
            if not line:
                continue
            try:
                rows.append([float(value) for value in line.split()])
            except ValueError:
                continue  # header line such as "channel counts"
    if not rows:
        raise ValueError(f"{path}: no numeric data found")

    ncols = {len(row) for row in rows}
    if len(ncols) != 1:
        raise ValueError(f"{path}: rows have different numbers of columns {ncols}")
    table = np.array(rows)

    if table.shape[1] == 1:
        counts = table[:, 0]
        channels = np.arange(counts.size, dtype=float)
        errors = _poisson_errors(counts)
    elif table.shape[1] == 2:
        channels, counts = table[:, 0], table[:, 1]
        errors = _poisson_errors(counts)
    else:
        channels, counts, errors = table[:, 0], table[:, 1], table[:, 2].copy()
        errors[errors <= 0] = ZERO_COUNT_ERROR
    return channels, counts, errors


def load_root_histogram(path, root_object=None, nbins=None, hist_range=None):
    """
    Read a spectrum from a ROOT file (needs the uproot package).

    root_object
        None              the file's only TH1
        "name"            that TH1 (directories allowed: "dir/name")
        "tree/branch"     event-mode data, histogrammed here
        "tree/branch[i]"  element i of an array branch (e.g. one ADC channel)
    nbins, hist_range
        Binning for event-mode data. Default: one bin per integer channel
        from 0 to the largest value.
    """
    try:
        import uproot
    except ImportError as exc:
        raise ImportError("reading ROOT files needs uproot (pip install uproot)") from exc

    rootfile = uproot.open(path)
    classes = rootfile.classnames()

    if root_object is None:
        hists = [name for name, cls in classes.items() if cls.startswith("TH1")]
        if len(hists) != 1:
            raise ValueError(
                f"{path}: found {len(hists)} TH1 histograms; choose one with "
                f"file.root:name or --root-object. Contents: {sorted(classes)}"
            )
        root_object = hists[0]

    # An optional trailing "[i]" selects one element of an array branch.
    index = None
    name = root_object
    if name.endswith("]") and "[" in name:
        base, idx = name[:-1].rsplit("[", 1)
        if idx.isdigit():
            name, index = base, int(idx)

    # --- histogram object --------------------------------------------------
    hist = _find_root_item(rootfile, root_object) or _find_root_item(rootfile, name)
    if hist is not None and hasattr(hist, "to_numpy"):
        counts, edges = hist.to_numpy(flow=False)
        counts = np.asarray(counts, dtype=float)
        if counts.ndim != 1:
            raise ValueError(f"{root_object} is not a 1-D histogram")
        centers = 0.5 * (edges[:-1] + edges[1:])
        errors = np.asarray(hist.errors(flow=False), dtype=float)
        errors[errors <= 0] = ZERO_COUNT_ERROR
        return centers, counts, errors

    # --- event-mode branch: "tree/branch" ------------------------------------
    parts = name.split("/")
    for split in range(1, len(parts)):
        tree = _find_root_item(rootfile, "/".join(parts[:split]))
        if tree is None or not hasattr(tree, "arrays"):
            continue
        branch_name = "/".join(parts[split:])
        matches = [key for key in tree.keys() if key == branch_name
                   or key.split("[")[0] == branch_name]
        if not matches:
            continue
        values = tree[matches[0]].array(library="np")
        if values.dtype == object:  # jagged arrays: flatten
            values = np.concatenate([np.ravel(v) for v in values])
        values = np.asarray(values, dtype=float)
        if values.ndim == 2:
            if index is None:
                raise ValueError(f"{matches[0]} is an array branch; add [index]")
            values = values[:, index]
        values = values[np.isfinite(values)]
        if values.size == 0:
            raise ValueError(f"{path}: branch '{root_object}' has no finite entries")
        if hist_range is None:
            hist_range = (-0.5, math.floor(values.max()) + 0.5)
        if nbins is None:
            nbins = int(round(hist_range[1] - hist_range[0]))
        counts, edges = np.histogram(values, bins=nbins, range=hist_range)
        counts = counts.astype(float)
        return 0.5 * (edges[:-1] + edges[1:]), counts, _poisson_errors(counts)

    raise KeyError(f"{path}: '{root_object}' is neither a TH1 nor tree/branch. "
                   f"Contents: {sorted(classes)}")


def _find_root_item(rootfile, key):
    """rootfile[key], or None if it does not exist."""
    try:
        return rootfile[key]
    except Exception:
        return None


def split_root_spec(spec):
    """'file.root:object' -> (Path('file.root'), 'object'); anything else -> (Path, None)."""
    text = str(spec)
    if ".root:" in text:
        file_part, obj = text.split(".root:", 1)
        return Path(file_part + ".root"), obj or None
    return Path(text), None


def rebin_spectrum(channels, counts, errors, factor):
    """Merge `factor` adjacent bins (leftover bins at the end are dropped)."""
    factor = int(factor)
    if factor <= 1:
        return channels, counts, errors
    n = (counts.size // factor) * factor
    shape = (-1, factor)
    channels = channels[:n].reshape(shape).mean(axis=1)
    counts = counts[:n].reshape(shape).sum(axis=1)
    errors = np.sqrt((np.where(errors[:n] == ZERO_COUNT_ERROR, 0.0, errors[:n]) ** 2)
                     .reshape(shape).sum(axis=1))
    errors[errors <= 0] = ZERO_COUNT_ERROR
    return channels, counts, errors


def load_spectrum(path, root_object=None, nbins=None, hist_range=None, rebin=1, name=None):
    """
    Load one spectrum and return a dictionary
        name, file, channels, counts, errors, bin_edges
    `path` is a histogram text file or a ROOT file; for ROOT, the object can
    be given as root_object or as "file.root:object". The x axis is the one
    stored in the file (text: first column; TH1: bin centres; event data:
    the recorded value, binned with nbins/hist_range). rebin merges bins.
    name (default: file name without extension) is used for titles and plots.
    """
    path, obj = split_root_spec(path)
    root_object = root_object or obj
    if path.suffix.lower() == ".root":
        channels, counts, errors = load_root_histogram(path, root_object, nbins, hist_range)
    else:
        channels, counts, errors = load_text_histogram(path)
    channels, counts, errors = rebin_spectrum(channels, counts, errors, rebin)

    return {
        "name": name or path.stem,
        "file": str(path),
        "channels": channels,
        "counts": counts,
        "errors": errors,
        "bin_edges": _bin_edges_from_centers(channels),
    }


# =============================================================================
# 2. The cliff (edge) function
# =============================================================================
def cliff_function(x, scale, x0, sigma, alpha, background):
    """
    Gaussian-broadened falling edge with a linearly sloped plateau:

        N(x) = scale * { [1 + alpha (x - x0)] * 0.5 * erfc((x - x0) / (sqrt2 sigma))
                         - alpha sigma / sqrt(2 pi) * exp(-(x - x0)^2 / (2 sigma^2)) }
               + background

        scale       plateau height just below the edge (counts / channel)
        x0          edge position (channel)
        sigma       Gaussian width = energy resolution (channel)
        alpha       fractional plateau slope (1/channel); 0 = flat plateau
        background  constant background (counts / channel)
    """
    x = np.asarray(x, dtype=float)
    u = (x - x0) / (math.sqrt(2.0) * sigma)
    step = 0.5 * (1.0 - erf(u))                                  # smeared step
    slope_term = (1.0 + alpha * (x - x0)) * step                 # sloped plateau
    gauss_term = alpha * sigma / math.sqrt(2.0 * math.pi) * np.exp(-u * u)
    return scale * (slope_term - gauss_term) + background


PARAMETER_NAMES = ["scale", "x0", "sigma", "alpha", "background"]


# =============================================================================
# 3. Fit window and starting values
# =============================================================================
def _smooth(counts, width=5):
    """Moving average, used only to locate the edge."""
    kernel = np.ones(width) / width
    return np.convolve(counts, kernel, mode="same")


def find_edge_window(spectrum, search_range=None, low_margin=None, high_margin=None):
    """
    Automatic fit window around the highest-channel falling edge in search_range.

    An edge is a local maximum of the drop of the smoothed spectrum that is
    at least EDGE_MIN_FRACTION of the steepest drop; the highest-channel one
    is taken (surface edge of the heaviest element). The window reaches ~8
    widths (at least 20 bins) below the edge and ~5 widths (at least 8
    bins) above it. Check the fit plot; for spectra with several nearby
    edges give the window by hand.
    """
    channels, counts = spectrum["channels"], spectrum["counts"]
    mask = np.ones(channels.size, bool)
    if search_range is not None:
        mask = (channels >= search_range[0]) & (channels <= search_range[1])
    idx = np.flatnonzero(mask)
    if idx.size < 10:
        raise ValueError("search range for the automatic edge is too small")

    smooth = _smooth(counts)
    drop = -np.gradient(smooth)
    drop[~mask] = -np.inf
    drop[: idx[0] + 3] = -np.inf          # moving-average end effects
    drop[idx[-1] - 2:] = -np.inf
    strong = drop >= EDGE_MIN_FRACTION * np.max(drop)
    peaks = np.flatnonzero(strong[1:-1] & (drop[1:-1] >= drop[:-2]) & (drop[1:-1] >= drop[2:])) + 1
    i_edge = int(peaks[-1]) if peaks.size else int(np.argmax(drop))

    # Rough width: channels between 84% and 16% of the step height.
    plateau = np.median(smooth[max(0, i_edge - 15): max(1, i_edge - 5)])
    floor = np.median(smooth[i_edge + 5: i_edge + 15]) if i_edge + 6 < smooth.size else 0.0
    above_84 = np.flatnonzero(smooth[:i_edge] > floor + 0.84 * (plateau - floor))
    below_16 = np.flatnonzero(smooth[i_edge:] < floor + 0.16 * (plateau - floor))
    i84 = above_84[-1] if above_84.size else i_edge - 1
    i16 = i_edge + (below_16[0] if below_16.size else 1)
    width = max(1, i16 - i84) / 2.0

    # Margins are counted in bins, then converted to x units.
    step = float(np.median(np.diff(channels)))
    low_margin = low_margin or max(20, int(round(8 * width)))
    high_margin = high_margin or max(8, int(round(5 * width)))
    low = max(channels[idx[0]], channels[i_edge] - low_margin * step)
    high = min(channels[idx[-1]], channels[i_edge] + high_margin * step)

    # Second pass: a quick fit gives x0 and sigma; the final window reaches
    # 10 sigma below and 6 sigma above the edge (at least 20 / 8 bins).
    try:
        first = fit_cliff(spectrum, (low, high))
        x0, sigma = first["params"][1], first["params"][2]
        if not first["at_bound"] and sigma > 0:
            low = max(channels[idx[0]], x0 - max(20 * step, 10 * sigma))
            high = min(channels[idx[-1]], x0 + max(8 * step, 6 * sigma))
            low = float(channels[np.argmin(np.abs(channels - low))])
            high = float(channels[np.argmin(np.abs(channels - high))])
    except (RuntimeError, ValueError):
        pass
    return float(low), float(high)


def initial_guess(x, y):
    """Starting values estimated from the data in the window."""
    n = x.size
    plateau = float(np.mean(y[: max(3, n // 5)]))       # first 20 % of window
    background = float(np.mean(y[-max(3, n // 8):]))    # last ~12 % of window
    half = background + 0.5 * (plateau - background)
    below = np.flatnonzero(y < half)
    x0 = float(x[below[0]]) if below.size else float(x[n // 2])
    step = float(np.median(np.diff(x))) if n > 1 else 1.0
    return [max(plateau - background, 1.0), x0, 1.5 * step, 0.0, background]


# =============================================================================
# 4. Fitting
# =============================================================================
def fit_cliff(spectrum, window, fit_slope=True, alpha_bounds=(-np.inf, np.inf)):
    """
    Weighted least-squares fit of cliff_function to the channels in
    window = (low, high), both ends included. fit_slope=False fixes alpha = 0.
    Returns values, uncertainties, covariance, chi2, ndf and the inflection
    point of the fitted curve.
    """
    low, high = window
    channels = spectrum["channels"]
    mask = (channels >= low) & (channels <= high)
    x = channels[mask]
    y = spectrum["counts"][mask]
    dy = spectrum["errors"][mask]
    n_free = 5 if fit_slope else 4
    if x.size <= n_free:
        raise ValueError(f"{spectrum['name']}: window {window} has only {x.size} channels")

    p0 = initial_guess(x, y)
    # Bounds: positive height and width, edge inside the window.
    lower = [0.0, low, 1e-3, alpha_bounds[0], -np.inf]
    upper = [np.inf, high, high - low, alpha_bounds[1], np.inf]
    p0[3] = float(np.clip(p0[3], *alpha_bounds))

    if fit_slope:
        model = cliff_function
    else:  # alpha fixed to zero
        def model(xx, scale, x0, sigma, background):
            return cliff_function(xx, scale, x0, sigma, 0.0, background)
        del p0[3], lower[3], upper[3]

    params, cov = optimize.curve_fit(
        model, x, y, p0=p0, sigma=dy, absolute_sigma=True,
        bounds=(lower, upper), maxfev=100000,
    )

    if not fit_slope:  # put alpha = 0 back so results always have 5 entries
        params = np.insert(params, 3, 0.0)
        cov = np.insert(np.insert(cov, 3, 0.0, axis=0), 3, 0.0, axis=1)

    errors = np.sqrt(np.diag(cov))
    residuals = (y - cliff_function(x, *params)) / dy
    chi2 = float(np.sum(residuals ** 2))
    ndf = int(x.size - n_free)
    reduced = chi2 / ndf

    scale, x0, sigma, alpha, background = params
    # Inflection point x0 + alpha*sigma^2, error from the covariance.
    grad = np.array([0.0, 1.0, 2.0 * alpha * sigma, sigma ** 2, 0.0])
    inflection_err = float(np.sqrt(grad @ cov @ grad))

    # Parameters that ended on a bound (their errors are not meaningful).
    bounds_all = [(0.0, np.inf), (low, high), (1e-3, high - low), alpha_bounds, (-np.inf, np.inf)]
    at_bound = [name for name, value, (lo, hi) in zip(PARAMETER_NAMES, params, bounds_all)
                if (fit_slope or name != "alpha")
                and (np.isclose(value, lo, atol=1e-6) or np.isclose(value, hi, atol=1e-6))]

    return {
        "window": (float(low), float(high)),
        "fit_slope": fit_slope,
        "params": params,
        "errors": errors,
        "covariance": cov,
        "chi2": chi2,
        "ndf": ndf,
        "reduced_chi2": reduced,
        "inflection": float(x0 + alpha * sigma ** 2),
        "inflection_err": inflection_err,
        "at_bound": at_bound,
        "n_points": int(x.size),
    }


# =============================================================================
# 5. Plots
# =============================================================================
def _save(fig, path, show):
    import matplotlib.pyplot as plt

    fig.savefig(path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return path


def _make_room_for_legend(ax, legend, x, y_top, pad=0.04):
    """
    Raise the top of the y axis until nothing plotted (points incl. error
    bars, fit curve) lies under the legend box, keeping a margin `pad`
    (axes fraction). x, y_top: positions and upper ends of everything plotted.
    """
    ax.figure.canvas.draw()
    box = legend.get_window_extent().transformed(ax.transAxes.inverted())
    xmin, xmax = ax.get_xlim()
    x_left = xmin + (box.x0 - pad) * (xmax - xmin)  # data x where the legend starts
    under = (np.asarray(x) >= x_left) & np.isfinite(y_top)
    if not under.any():
        return
    frac = max(box.y0 - pad, 0.1)                   # free height below the legend
    log = ax.get_yscale() == "log"
    ymin, ymax = ax.get_ylim()
    top = float(np.max(np.asarray(y_top)[under]))
    if log:
        if top <= 0:
            return
        new_top = 10 ** (math.log10(ymin) + (math.log10(top) - math.log10(ymin)) / frac)
    else:
        new_top = ymin + (top - ymin) / frac
    if new_top > ymax:
        ax.set_ylim(ymin, new_top)


def _finish_axes(ax, title):
    """Title, axis labels, grid."""
    ax.set_title(title)
    ax.set_xlabel("Channel")
    ax.set_ylabel("Counts")
    ax.grid(True)


def plot_spectrum(spectrum, xlim=None, log=False, show=False, plot_dir=PLOT_DIR):
    """Plot one spectrum as-is. Title and file name: <run>."""
    import matplotlib.pyplot as plt

    channels, counts, errors = spectrum["channels"], spectrum["counts"], spectrum["errors"]
    mask = np.ones(channels.size, bool)
    if xlim is not None:
        mask = (channels >= xlim[0]) & (channels <= xlim[1])

    fig, ax = plt.subplots()
    ax.errorbar(channels[mask], counts[mask], yerr=errors[mask], **DATA_STYLE)
    ax.set_yscale("log" if log else "linear")
    if xlim is not None:
        ax.set_xlim(*xlim)
    _finish_axes(ax, spectrum["name"])
    legend = ax.legend(loc="upper right")
    _make_room_for_legend(ax, legend, channels[mask], counts[mask] + errors[mask])
    return _save(fig, plot_dir / f"{spectrum['name']}.png", show)


def plot_cliff_fit(spectrum, result, show=False, plot_dir=PLOT_DIR):
    """
    Data around the fit window with the fitted curve; fit results in the
    legend. Title and file name: <run> fitted.
    """
    import matplotlib.pyplot as plt

    low, high = result["window"]
    channels = spectrum["channels"]
    margin = FIT_PLOT_MARGIN * float(np.median(np.diff(channels)))
    mask = (channels >= low - margin) & (channels <= high + margin)
    params, errors = result["params"], result["errors"]
    x, y, dy = channels[mask], spectrum["counts"][mask], spectrum["errors"][mask]

    fig, ax = plt.subplots()
    ax.errorbar(x, y, yerr=dy, **DATA_STYLE)
    fit_x = np.linspace(low, high, 500)
    fit_y = cliff_function(fit_x, *params)
    ax.plot(fit_x, fit_y, color="red", linewidth=2, zorder=5, label="Fit")

    lines = [
        rf"$\chi^2$/ndf: {result['reduced_chi2']:.2f}",
        rf"$\chi^2$: {result['chi2']:.2f}, ndf: {result['ndf']}",
        rf"$x_0$ = {params[1]:.2f} $\pm$ {errors[1]:.2f} ch",
        rf"$\sigma$ = {params[2]:.2f} $\pm$ {errors[2]:.2f} ch",
    ]

    _finish_axes(ax, f"{spectrum['name']} fitted")
    legend = ax.legend(loc="upper right", title="\n".join(lines))
    _make_room_for_legend(ax, legend, np.concatenate([x, fit_x]),
                          np.concatenate([y + dy, fit_y]))
    return _save(fig, plot_dir / f"{spectrum['name']}_fitted.png", show)


# =============================================================================
# 6. Output tables
# =============================================================================
RESULT_COLUMNS = [
    "name", "file", "role", "target", "fit_low", "fit_high", "window_source", "n_points",
    "slope_fitted",
    "x0_ch", "x0_err_ch", "sigma_ch", "sigma_err_ch",
    "alpha_per_ch", "alpha_err_per_ch", "scale", "scale_err",
    "background", "background_err", "inflection_ch", "inflection_err_ch",
    "chi2", "ndf", "chi2_per_ndf", "params_at_bound",
]


def result_row(spectrum, result, window_source):
    """One row of the results table."""
    p, e = result["params"], result["errors"]
    row = {
        "name": spectrum["name"], "file": _relative(spectrum["file"]),
        "fit_low": result["window"][0], "fit_high": result["window"][1],
        "window_source": window_source, "n_points": result["n_points"],
        "slope_fitted": result["fit_slope"],
        "x0_ch": p[1], "x0_err_ch": e[1], "sigma_ch": p[2], "sigma_err_ch": e[2],
        "alpha_per_ch": p[3], "alpha_err_per_ch": e[3], "scale": p[0], "scale_err": e[0],
        "background": p[4], "background_err": e[4],
        "inflection_ch": result["inflection"], "inflection_err_ch": result["inflection_err"],
        "chi2": result["chi2"], "ndf": result["ndf"], "chi2_per_ndf": result["reduced_chi2"],
        "params_at_bound": ";".join(result["at_bound"]),
    }
    return row


def write_results(rows, output_dir, provenance):
    """Write Outputs/cliff_fit_results.csv (all numbers) and a readable summary."""
    csv_path = output_dir / "cliff_fit_results.csv"
    with open(csv_path, "w", newline="") as handle:
        handle.write(f"# {provenance}\n")
        writer = csv.DictWriter(handle, fieldnames=RESULT_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: (f"{v:.8g}" if isinstance(v, float) else v)
                             for k, v in row.items()})

    txt_path = output_dir / "cliff_fit_summary.txt"
    with open(txt_path, "w") as handle:
        handle.write(f"RBS cliff fits  --  {provenance}\n")
        handle.write("Uncertainties: 1 standard deviation from the fit covariance.\n")
        handle.write("\n")
        header = (f"{'run':<16}{'window':>12}{'x0 (ch)':>20}{'sigma (ch)':>17}"
                  f"{'alpha (1/ch)':>21}{'chi2':>9}{'ndf':>6}{'chi2/ndf':>10}")
        handle.write(header + "\n" + "-" * len(header) + "\n")
        for r in rows:
            handle.write(
                f"{r['name'][:15]:<16}"
                f"{int(r['fit_low']):>6}-{int(r['fit_high']):<5}"
                f"{r['x0_ch']:>12.3f} ± {r['x0_err_ch']:<5.3f}"
                f"{r['sigma_ch']:>9.3f} ± {r['sigma_err_ch']:<5.3f}"
                f"{r['alpha_per_ch']:>11.5f} ± {r['alpha_err_per_ch']:<7.5f}"
                f"{r['chi2']:>9.1f}{r['ndf']:>6}{r['chi2_per_ndf']:>10.2f}"
                + (f"   at bound: {r['params_at_bound']}" if r["params_at_bound"] else "")
                + "\n"
            )
    return csv_path, txt_path


def _relative(path):
    """Path relative to the RBS folder when possible."""
    try:
        return str(Path(path).resolve().relative_to(RBS_DIR))
    except ValueError:
        return str(path)


def _provenance():
    """Date (and git commit if available), written into the output files."""
    try:
        commit = subprocess.run(["git", "-C", str(RBS_DIR), "rev-parse", "--short", "HEAD"],
                                capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        commit = ""
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    return f"rbs_analysis.py, {stamp}" + (f", git {commit}" if commit else "")


# =============================================================================
# 7. Mass library, beam setup and energy calibration
# =============================================================================
def read_mass_library(path=MASS_LIBRARY):
    """
    Read mass_library.txt: a [beams] section (name, mass in u, note) and a
    [targets] section (id, mass in u, name, note). Each target line is one
    edge: the element or isotope whose surface edge is fitted.
    """
    path = Path(path)
    library = {"beams": {}, "targets": {}}
    section = None
    with open(path) as handle:
        for number, line in enumerate(handle, 1):
            text = line.split("#", 1)[0].strip()
            if not text:
                continue
            try:
                if text.startswith("[") and text.endswith("]"):
                    section = text[1:-1].strip().lower()
                    if section not in library:
                        raise ValueError(f"unknown section [{section}]")
                    continue
                fields = text.split()
                if section == "beams":
                    library["beams"][fields[0]] = {
                        "name": fields[0], "mass": float(fields[1]), "note": " ".join(fields[2:])}
                elif section == "targets":
                    library["targets"][fields[0]] = {
                        "id": fields[0], "mass": float(fields[1]), "name": fields[2],
                        "note": " ".join(fields[3:])}
                else:
                    raise ValueError("entry before [beams] or [targets]")
            except (IndexError, ValueError) as exc:
                raise ValueError(f"{path}, line {number}: {line.strip()!r}: {exc}") from exc
    return library


def print_mass_library(library):
    """The beams and targets of the library, with their ids."""
    print(f"Mass library ({_relative(MASS_LIBRARY)}):")
    print("  beams:   " + ", ".join(library["beams"]))
    print(f"  {'id':>4}  {'m2 (u)':>14}  name")
    for t in library["targets"].values():
        print(f"  {t['id']:>4}  {t['mass']:>14.6f}  {t['name']:<16} {t['note']}")


def kinematic_factor(m1, m2, theta_deg):
    """K = E1/E0 for elastic scattering of m1 on m2 at lab angle theta."""
    theta = math.radians(theta_deg)
    root = m2 ** 2 - (m1 * math.sin(theta)) ** 2
    if root < 0 or (m2 <= m1 and theta_deg >= 90.0):
        raise ValueError(f"mass {m1:g} u cannot scatter from mass {m2:g} u to {theta_deg:g} degrees")
    return ((m1 * math.cos(theta) + math.sqrt(root)) / (m1 + m2)) ** 2


def read_setup(path):
    """
    Data/<experiment>/setup.txt: beam, energy (MeV), angle (degrees), as
    key = value lines. Returns None if the file does not exist; a value left
    empty is None.
    """
    path = Path(path)
    if not path.exists():
        return None
    setup = {"beam": DEFAULT_BEAM, "energy": None, "angle": None, "tilt": None}
    with open(path) as handle:
        for number, line in enumerate(handle, 1):
            text = line.split("#", 1)[0].strip()
            if not text:
                continue
            key, _, value = (part.strip() for part in text.partition("="))
            if key not in setup or not _:
                raise ValueError(f"{path}, line {number}: {line.strip()!r}: "
                                 "expected beam/energy/angle/tilt = value")
            if key == "beam":
                setup["beam"] = value or DEFAULT_BEAM
            else:
                setup[key] = float(value) if value else None
    return setup


def write_setup(path, setup):
    """Write setup.txt (see read_setup)."""
    def show(value):
        return "" if value is None else f"{value:g}"
    with open(path, "w") as handle:
        handle.write(
            "# Beam and detector for the runs in this folder (energy calibration).\n"
            "# Written by rbs_analysis.py; edit it here, or run with --ask. Leave a value\n"
            "# empty if it is not known: the calibration is then skipped.\n"
            f"beam   = {setup['beam']:<10}# name from mass_library.txt [beams], or m1 in u\n"
            f"energy = {show(setup['energy']):<10}# beam energy E0 in MeV\n"
            f"angle  = {show(setup['angle']):<10}# scattering angle in degrees\n"
            f"tilt   = {show(setup.get('tilt')):<10}# target tilt: beam to target normal, degrees "
            "(empty: 0)\n")


def beam_mass(beam, library):
    """m1 in u from a beam name in the library, or a number."""
    if beam in library["beams"]:
        return library["beams"][beam]["mass"]
    try:
        return float(beam)
    except ValueError:
        raise ValueError(f"beam {beam!r} is not in {MASS_LIBRARY.name} "
                         f"({', '.join(library['beams'])}) and is not a mass") from None


def run_target(run, library):
    """{"label", "mass"} of the run's target (target=<id> or mass=<u>), or None."""
    if run.get("target") is not None:
        target = library["targets"].get(str(run["target"]))
        if target is None:
            raise ValueError(f"target={run['target']}: no such id in {MASS_LIBRARY.name}")
        return {"label": target["name"], "mass": target["mass"]}
    if run.get("mass") is not None:
        return {"label": f"m2={float(run['mass']):g}", "mass": float(run["mass"])}
    return None


def _ask(prompt, default=None, convert=str):
    """Ask in the terminal. Enter keeps the default, "-" clears it."""
    shown = f" [{default}]" if default not in (None, "") else ""
    while True:
        try:
            answer = input(f"{prompt}{shown}: ").strip()
        except EOFError:
            answer = ""
        if not answer:
            return default
        if answer == "-":
            return None
        try:
            return convert(answer)
        except ValueError as exc:
            print(f"   {exc}" if str(exc) else "   not understood, try again")


def ask_setup(path, library):
    """Ask for beam, energy and angle; write them to setup.txt."""
    current = read_setup(path) or {"beam": DEFAULT_BEAM, "energy": None, "angle": None}
    print(f"\nBeam and detector for {_relative(path.parent)} "
          "(Enter keeps the value in [ ], '-' leaves it empty)")
    print("  beams in the library: " + ", ".join(library["beams"]))

    def check_beam(text):
        beam_mass(text, library)
        return text

    def positive(text):
        value = float(text)
        if value <= 0:
            raise ValueError("must be positive")
        return value

    setup = {
        "beam": _ask("  beam", current["beam"], check_beam) or DEFAULT_BEAM,
        "energy": _ask("  beam energy E0 (MeV)", current["energy"], positive),
        "angle": _ask("  scattering angle (degrees)", current["angle"], positive),
        "tilt": current.get("tilt"),
    }
    write_setup(path, setup)
    print(f"  saved in {_relative(path)}")
    return setup


def ask_targets(runs, library, ask_all=False):
    """
    Ask for the target of every run that has none (every run if ask_all),
    then offer to write the answers into runs.txt as target=<id> / mass=<u>.
    """
    runs = [r for r in runs if r.get("role", "calibration") == "calibration"]
    todo = [r for r in runs if ask_all or (r.get("target") is None and r.get("mass") is None)]
    if not todo:
        return
    print(f"\nTargets for {_relative(todo[0]['run_list'])}")
    print_mass_library(library)
    print("Enter an id from the list or a mass in u (e.g. 62.93); "
          "Enter keeps the value in [ ] (none: run not used in the calibration).")

    def check(text):
        if text in library["targets"]:
            return ("target", text)
        try:
            return ("mass", f"{float(text):g}")
        except ValueError:
            raise ValueError(f"{text!r} is neither an id in the list nor a mass") from None

    changed = []
    for run in todo:
        current = (("target", run["target"]) if run.get("target") is not None else
                   ("mass", run["mass"]) if run.get("mass") is not None else None)
        shown = None if current is None else current[1]
        answer = _ask(f"  {run['label']}", shown, check)
        if answer is None or answer == shown:
            continue
        if isinstance(answer, str):          # default kept as a plain string
            continue
        key, value = answer
        run["target"], run["mass"] = (value, None) if key == "target" else (None, value)
        changed.append((run, key, value))

    if changed:
        save = _ask("Write these targets into runs.txt? (y/n)", "y")
        if save and save.lower().startswith("y"):
            for run, key, value in changed:
                set_run_option(run["run_list"], run["line"], key, value)
            print(f"  saved in {_relative(changed[0][0]['run_list'])}")


def set_run_option(path, line_number, key, value):
    """Set key=value on one line of a run list (target= and mass= replace each other)."""
    path = Path(path)
    lines = path.read_text().splitlines(keepends=True)
    line = lines[line_number - 1].rstrip("\n")
    code, hash_, comment = line.partition("#")
    for k in ("target", "mass"):
        code = re.sub(rf"\s+{k}=\S+", "", code)
    code = f"{code.rstrip()}   {key}={value}"
    lines[line_number - 1] = code + (f"   #{comment}" if hash_ else "") + "\n"
    path.write_text("".join(lines))


def fit_energy_calibration(points):
    """
    Weighted straight-line fit E = gain*x0 + offset to the calibration points
    (dicts with x0, x0_err in channels and energy in keV). The energies are
    exact and the edge positions carry the uncertainties, so the fit is done
    as x0 = a*E + c with weights 1/x0_err^2 and inverted: gain = 1/a,
    offset = -c/a, with the covariance propagated.
    """
    x = np.array([p["x0"] for p in points], float)
    sx = np.array([p["x0_err"] for p in points], float)
    energy = np.array([p["energy"] for p in points], float)
    if np.unique(np.round(energy, 6)).size < 2:
        raise ValueError("needs edges at two or more different energies")
    w = 1.0 / sx ** 2
    S, Se, See = w.sum(), (w * energy).sum(), (w * energy ** 2).sum()
    Sx, Sex = (w * x).sum(), (w * energy * x).sum()
    det = S * See - Se ** 2
    a = (S * Sex - Se * Sx) / det
    c = (See * Sx - Se * Sex) / det
    cov_ac = np.array([[S, -Se], [-Se, See]]) / det
    jac = np.array([[-1.0 / a ** 2, 0.0], [c / a ** 2, -1.0 / a]])   # d(gain, offset)/d(a, c)
    cov = jac @ cov_ac @ jac.T
    gain, offset = 1.0 / a, -c / a
    chi2 = float((w * (x - a * energy - c) ** 2).sum())
    ndf = x.size - 2
    fitted = gain * x + offset
    for p, e_fit in zip(points, fitted):
        p["energy_fit"] = float(e_fit)
        p["residual"] = float(p["energy"] - e_fit)
        p["residual_err"] = abs(gain) * p["x0_err"]
    return {
        "gain": gain, "offset": offset,
        "gain_err": math.sqrt(cov[0, 0]), "offset_err": math.sqrt(cov[1, 1]),
        "correlation": cov[0, 1] / math.sqrt(cov[0, 0] * cov[1, 1]),
        "covariance": cov, "chi2": chi2, "ndf": ndf,
        "reduced_chi2": chi2 / ndf if ndf > 0 else float("nan"),
        "points": points,
    }


def energy_calibration(rows, setup, setup_path, library, title, plot_dir, output_dir, show=False):
    """
    Calibrate one experiment from its fitted edges, or print what is missing.
    rows: results of analyse_runs (with the run's target attached).
    """
    print("Energy calibration:")
    samples = [r["name"] for r in rows if r.get("role", "calibration") != "calibration"]
    rows = [r for r in rows if r.get("role", "calibration") == "calibration"]
    if samples:
        print(f"   sample runs (role=thickness, not used): {', '.join(samples)}")
    missing = []
    if setup is None:
        missing.append(f"no {_relative(setup_path)}: run again to be asked for the beam, "
                       "energy and angle (or use --ask)")
    else:
        empty = [k for k in ("energy", "angle") if setup[k] is None]
        if empty:
            missing.append(f"beam {' and '.join(empty)} not given in {_relative(setup_path)}")
    no_target = [r["name"] for r in rows if r.get("target_info") is None]
    with_target = [r for r in rows if r.get("target_info") is not None]
    checks = [r for r in with_target if not r.get("calibrate", True)]
    with_target = [r for r in with_target if r.get("calibrate", True)]
    energies = set()
    if setup is not None and not missing:
        m1 = beam_mass(setup["beam"], library)
        for r in with_target + checks:
            r["kinematic_factor"] = kinematic_factor(m1, r["target_info"]["mass"], setup["angle"])
            r["edge_energy"] = r["kinematic_factor"] * setup["energy"] * 1000.0
            if r.get("calibrate", True):
                energies.add(round(r["edge_energy"], 6))
    if no_target:
        print(f"   no target for {', '.join(no_target)}: add target=<id> "
              f"({MASS_LIBRARY.name}) or mass=<u> in runs.txt, or use --ask")
    distinct = len(energies) if not missing else len({r["target_info"]["mass"] for r in with_target})
    if distinct < 2:
        missing.append(f"needs fitted edges of at least two different targets "
                       f"(have {distinct})")
    if missing:
        for m in missing:
            print(f"   {m}")
        print("   -> skipped\n")
        return None

    def point(r):
        return {"name": r["name"], "target": r["target_info"]["label"],
                "m2": r["target_info"]["mass"], "K": r["kinematic_factor"],
                "energy": r["edge_energy"], "x0": r["x0_ch"], "x0_err": r["x0_err_ch"],
                "sigma": r["sigma_ch"], "sigma_err": r["sigma_err_ch"],
                "in_fit": r.get("calibrate", True)}
    cal = fit_energy_calibration([point(r) for r in with_target])
    for c in map(point, checks):           # cross-checks: compared with the line, not fitted
        c["energy_fit"] = cal["gain"] * c["x0"] + cal["offset"]
        c["residual"] = c["energy"] - c["energy_fit"]
        c["residual_err"] = abs(cal["gain"]) * c["x0_err"]
        cal["points"].append(c)
    cal["setup"] = dict(setup, m1=beam_mass(setup["beam"], library))
    if no_target:
        print("   (runs without a target are not used)")
    for c in cal["points"]:
        if not c["in_fit"]:
            print(f"   cross-check {c['name']} ({c['target']}, calibrate=no): "
                  f"residual {c['residual']:+.2f} ± {c['residual_err']:.2f} keV")
    print(f"   gain = {cal['gain']:.4f} ± {cal['gain_err']:.4f} keV/ch, "
          f"offset = {cal['offset']:.2f} ± {cal['offset_err']:.2f} keV, "
          f"chi2/ndf = {cal['chi2']:.1f}/{cal['ndf']} "
          f"({sum(p['in_fit'] for p in cal['points'])} edges)")
    txt_path, csv_path = write_energy_calibration(cal, output_dir, _provenance())
    plot_path = plot_energy_calibration(cal, title, plot_dir, show)
    print(f"   {_relative(txt_path)}, {_relative(csv_path)}\n   {_relative(plot_path)}\n")
    return cal


CALIBRATION_COLUMNS = ["name", "target", "in_fit", "m2_u", "K", "edge_energy_keV", "x0_ch", "x0_err_ch",
                       "energy_fit_keV", "residual_keV", "residual_err_keV",
                       "sigma_ch", "sigma_err_ch", "sigma_keV", "sigma_err_keV", "fwhm_keV"]


def _calibration_rows(cal):
    g = cal["gain"]
    for p in cal["points"]:
        yield {"name": p["name"], "target": p["target"],
               "in_fit": "yes" if p["in_fit"] else "no", "m2_u": p["m2"], "K": p["K"],
               "edge_energy_keV": p["energy"], "x0_ch": p["x0"], "x0_err_ch": p["x0_err"],
               "energy_fit_keV": p["energy_fit"], "residual_keV": p["residual"],
               "residual_err_keV": p["residual_err"],
               "sigma_ch": p["sigma"], "sigma_err_ch": p["sigma_err"],
               "sigma_keV": abs(g) * p["sigma"], "sigma_err_keV": abs(g) * p["sigma_err"],
               "fwhm_keV": 2.3548 * abs(g) * p["sigma"]}


def write_energy_calibration(cal, output_dir, provenance):
    """Outputs/energy_calibration.txt (readable) and .csv (per-edge numbers)."""
    output_dir.mkdir(parents=True, exist_ok=True)
    s = cal["setup"]
    head = (f"beam {s['beam']} (m1 = {s['m1']:.6f} u), E0 = {s['energy']:g} MeV, "
            f"scattering angle {s['angle']:g} degrees")
    fit = (f"gain = {cal['gain']:.8g} +- {cal['gain_err']:.3g} keV/ch, "
           f"offset = {cal['offset']:.8g} +- {cal['offset_err']:.3g} keV, "
           f"correlation = {cal['correlation']:.4f}, chi2 = {cal['chi2']:.4g}, ndf = {cal['ndf']}")
    csv_path = output_dir / "energy_calibration.csv"
    with open(csv_path, "w", newline="") as handle:
        handle.write(f"# {provenance}\n# {head}\n# E = gain*x0 + offset: {fit}\n")
        writer = csv.DictWriter(handle, fieldnames=CALIBRATION_COLUMNS)
        writer.writeheader()
        for row in _calibration_rows(cal):
            writer.writerow({k: (f"{v:.8g}" if isinstance(v, float) else v) for k, v in row.items()})

    txt_path = output_dir / "energy_calibration.txt"
    with open(txt_path, "w") as handle:
        handle.write(f"RBS energy calibration  --  {provenance}\n{head}\n")
        handle.write("Fit E = gain * x0 + offset, edge energies K*E0 exact, weights from the x0 "
                     "uncertainties.\nUncertainties: 1 standard deviation from the fit; "
                     "the uncertainty of E0 is not included.\n\n")
        handle.write(f"gain     = {cal['gain']:.5f} ± {cal['gain_err']:.5f} keV/ch\n")
        handle.write(f"offset   = {cal['offset']:.3f} ± {cal['offset_err']:.3f} keV\n")
        handle.write(f"correlation(gain, offset) = {cal['correlation']:.4f}\n")
        handle.write(f"chi2 = {cal['chi2']:.1f}, ndf = {cal['ndf']}"
                     + (f", chi2/ndf = {cal['reduced_chi2']:.2f}" if cal["ndf"] > 0 else
                        " (two edges: the line goes through both points)") + "\n\n")
        header = (f"{'run':<16}{'target':<15}{'m2 (u)':>11}{'K':>9}{'K*E0 (keV)':>12}"
                  f"{'x0 (ch)':>18}{'residual (keV)':>18}{'sigma (keV)':>16}{'FWHM (keV)':>12}")
        handle.write(header + "\n" + "-" * len(header) + "\n")
        for r in _calibration_rows(cal):
            handle.write(f"{r['name'][:15]:<16}{r['target'][:14]:<15}{r['m2_u']:>11.4f}"
                         f"{r['K']:>9.5f}{r['edge_energy_keV']:>12.2f}"
                         f"{r['x0_ch']:>10.3f} ± {r['x0_err_ch']:<5.3f}"
                         f"{r['residual_keV']:>9.2f} ± {r['residual_err_keV']:<6.2f}"
                         f"{r['sigma_keV']:>8.2f} ± {r['sigma_err_keV']:<5.2f}"
                         f"{r['fwhm_keV']:>10.2f}"
                         + ("   cross-check, not in the fit" if r["in_fit"] == "no" else "") + "\n")
    return txt_path, csv_path


def plot_energy_calibration(cal, title, plot_dir=PLOT_DIR, show=False):
    """Edge energy vs. x0 with the fitted line, and the residuals below."""
    import matplotlib.pyplot as plt

    pts = cal["points"]
    x = np.array([p["x0"] for p in pts])
    used = np.array([p["in_fit"] for p in pts])
    span = max(x.max() - x.min(), 1.0)
    line_x = np.linspace(x.min() - 0.08 * span, x.max() + 0.08 * span, 200)

    fig, (ax, ax_res) = plt.subplots(2, 1, sharex=True, figsize=(FIGSIZE[0], FIGSIZE[1] * 1.15),
                                     gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05})
    ax.plot(line_x, cal["gain"] * line_x + cal["offset"], color="red", linewidth=2, label="Fit")
    styles = [(used, dict(color="black", label="Edges")),
              (~used, dict(color="#0072B2", markerfacecolor="white",
                           label="Cross-check (not in fit)"))]
    for mask, style in styles:
        if mask.any():
            sel = [p for p, m in zip(pts, mask) if m]
            ax.errorbar([p["x0"] for p in sel], [p["energy"] for p in sel],
                        xerr=[p["x0_err"] for p in sel], fmt="o", markersize=5, capsize=2, **style)
            ax_res.errorbar([p["x0"] for p in sel], [p["residual"] for p in sel],
                            yerr=[p["residual_err"] for p in sel], fmt="o", markersize=5,
                            capsize=2, **{k: v for k, v in style.items() if k != "label"})
    for p in pts:
        # A point with a close neighbour on its right gets its label on the left.
        crowded = any(0 < q["x0"] - p["x0"] < 0.05 * span for q in pts)
        ax.annotate(p["target"], (p["x0"], p["energy"]), textcoords="offset points",
                    xytext=(-8, 4) if crowded else (6, -14), ha="right" if crowded else "left",
                    fontsize=FONT_SIZE - 1)
    lines = [rf"gain = {cal['gain']:.4f} $\pm$ {cal['gain_err']:.4f} keV/ch",
             rf"offset = {cal['offset']:.2f} $\pm$ {cal['offset_err']:.2f} keV",
             rf"$\chi^2$: {cal['chi2']:.1f}, ndf: {cal['ndf']}"]
    ax.legend(loc="upper left", title="\n".join(lines))
    ax.set_title(title)
    ax.set_ylabel(r"Edge energy $KE_0$ (keV)")
    ax.grid(True)

    ax_res.axhline(0.0, color="red", linewidth=1.5)
    ax_res.set_xlabel(r"Edge position $x_0$ (channel)")
    ax_res.set_ylabel("Data $-$ fit (keV)")
    ax_res.grid(True)
    return _save(fig, plot_dir / "energy_calibration.png", show)


# =============================================================================
# 7b. Layer thickness from the backing-edge shift (draft)
# =============================================================================
# Relative uncertainty assigned to the stopping powers (SRIM-type, 4He in light
# elements); it enters the areal density in full and is quoted separately.
STOPPING_UNCERTAINTY = 0.05
INTEGRATION_STEPS = 200
U_TO_UG = 1.66053907e-18        # 1 u in micrograms


def _slow_down(energy, composition, areal_density, cos_angle, steps=INTEGRATION_STEPS):
    """
    Energy (keV) after a path through areal_density (1e15 molecules/cm^2,
    measured along the target normal) at an angle with cos_angle to the normal:
    dE/dt = -S(E)/cos_angle, integrated with fourth-order Runge-Kutta.
    """
    h = areal_density / cos_angle / steps

    def rate(e):
        return -1e-3 * float(stopping.stopping(composition, max(e, 1.0)))   # eV -> keV
    e = float(energy)
    for _ in range(steps):
        k1 = rate(e)
        k2 = rate(e + 0.5 * h * k1)
        k3 = rate(e + 0.5 * h * k2)
        k4 = rate(e + h * k3)
        e += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
    return e


def backing_edge_energy(e0, k_backing, composition, areal_density, cos_in, cos_out):
    """
    Energy of particles scattered from the backing just below a layer of
    areal_density: slowed down on the way in (E1), scattered (K*E1), slowed
    down on the way out.
    """
    e1 = _slow_down(e0, composition, areal_density, cos_in)
    return _slow_down(k_backing * e1, composition, areal_density, cos_out)


def areal_density_from_shift(delta_e, e0, k_backing, composition, cos_in, cos_out):
    """Areal density (1e15/cm^2) whose backing-edge shift K*E0 - E_edge equals delta_e."""
    def shift(nt):
        return k_backing * e0 - backing_edge_energy(e0, k_backing, composition, nt,
                                                    cos_in, cos_out)
    if delta_e <= 0:
        return 0.0
    high = 10.0
    while shift(high) < delta_e:
        high *= 2.0
        if high > 1e7:
            raise ValueError("shift larger than the beam can lose in this layer")
    return optimize.brentq(lambda nt: shift(nt) - delta_e, 0.0, high, xtol=1e-6)


def layer_thickness(rows, cal, setup, library, output_dir):
    """
    Thickness of the layer on each thickness run with layer=<composition>.

    The backing edge of a covered sample lies below that of the bare backing
    by the energy the particles lose in the layer on the way in and on the way
    out. That shift is taken relative to the blank run (blank=<name>, both
    edges in the same calibration, so the offset cancels), or else relative to
    K*E0 of the backing (target=). The areal density N*t follows by
    integrating dE/d(Nt) = -S(E)/cos(angle) along both paths (exact for a
    uniform layer, no approximation for the energy dependence of S); the
    surface-energy approximation N*t = dE/[S]_0 with
    [S]_0 = K*S(E0)/cos(t1) + S(K*E0)/cos(t2) is given for comparison.
    Geometry: incidence angle t1 = tilt, exit angle t2 = 180 - angle - tilt
    (beam, detector and target normal in one plane).
    """
    todo = [r for r in rows if r.get("role") == "thickness" and r.get("layer")]
    if not todo:
        return None
    print("Layer thickness (draft):")
    if setup is None or setup["energy"] is None or setup["angle"] is None:
        print("   beam energy and angle needed in setup.txt -> skipped\n")
        return None
    by_name = {r["name"]: r for r in rows}
    m1 = beam_mass(setup["beam"], library)
    e0 = setup["energy"] * 1000.0
    tilt = setup.get("tilt") or 0.0
    theta1, theta2 = tilt, 180.0 - setup["angle"] - tilt
    cos_in, cos_out = math.cos(math.radians(theta1)), math.cos(math.radians(theta2))
    gain, gain_err = cal["gain"], cal["gain_err"]
    lines = [f"Layer thickness from the backing-edge shift  --  {_provenance()}",
             f"Beam {setup['beam']}, E0 = {e0:g} keV, scattering angle {setup['angle']:g} deg, "
             f"tilt {tilt:g} deg: incidence {theta1:g} deg, exit {theta2:g} deg to the normal.",
             f"Energy calibration: {cal.get('method', 'target edges')}, gain {gain:.5f} keV/ch.",
             f"Stopping: {stopping.LIBRARY.name} (SRIM-2013 protons, ZBL 4He scaling); "
             f"{100 * STOPPING_UNCERTAINTY:g}% assigned, quoted as 'stop.'.", ""]
    results = []
    for r in todo:
        info = r.get("target_info") or run_target(r, library)
        if info is None:
            print(f"   {r['name']}: no target= for the backing edge -> skipped")
            continue
        k = kinematic_factor(m1, info["mass"], setup["angle"])
        x, sx = r["x0_ch"], r["x0_err_ch"]
        blank = by_name.get(r.get("blank")) if r.get("blank") else None
        if r.get("blank") and blank is None:
            print(f"   {r['name']}: blank run {r['blank']!r} not found -> skipped")
            continue
        if blank is not None:
            xb, sxb = blank["x0_ch"], blank["x0_err_ch"]
            delta = gain * (xb - x)
            delta_err = math.hypot(gain * math.hypot(sx, sxb), gain_err * (xb - x))
            reference = f"blank {blank['name']}"
            e_blank, e_blank_err = source_calibration.to_energy(cal, xb, sxb)
            lines.append(f"{blank['name']} (blank): edge {e_blank:.1f} ± {e_blank_err:.1f} keV, "
                         f"K*E0 - E = {k * e0 - e_blank:+.1f} ± {e_blank_err:.1f} keV "
                         "(checks calibration and beam energy)")
        else:
            e_edge, e_edge_err = source_calibration.to_energy(cal, x, sx)
            delta, delta_err = k * e0 - e_edge, e_edge_err
            reference = f"K*E0 of {info['label']}"
        comp = stopping.parse_composition(r["layer"])
        mass = stopping.layer_mass(r["layer"])
        nt = areal_density_from_shift(delta, e0, k, comp, cos_in, cos_out)
        # statistical error through the slope d(Nt)/d(dE)
        step = max(delta_err, 0.1)
        slope = (areal_density_from_shift(delta + step, e0, k, comp, cos_in, cos_out) - nt) / step
        nt_stat = abs(slope) * delta_err
        nt_stop = STOPPING_UNCERTAINTY * nt
        eps0 = (k * float(stopping.stopping(comp, e0)) / cos_in
                + float(stopping.stopping(comp, k * e0)) / cos_out)
        nt_surface = 1e3 * delta / eps0                 # keV / (eV per 1e15 cm^-2)
        ug = nt * mass * U_TO_UG * 1e15
        result = {"name": r["name"], "layer": r["layer"], "reference": reference,
                  "delta_keV": delta, "delta_err_keV": delta_err,
                  "areal_density_1e15": nt, "stat_1e15": nt_stat, "stop_1e15": nt_stop,
                  "surface_approx_1e15": nt_surface, "ug_per_cm2": ug,
                  "ug_stat": ug * nt_stat / nt if nt else 0.0,
                  "ug_stop": ug * STOPPING_UNCERTAINTY}
        results.append(result)
        lines += [
            f"{r['name']}: layer {r['layer']} on {info['label']}, shift relative to {reference}: "
            f"dE = {delta:.2f} ± {delta_err:.2f} keV",
            f"   N*t = {nt:.1f} ± {nt_stat:.1f} (stat.) ± {nt_stop:.1f} (stop.) x 1e15 /cm^2"
            f"  = {ug:.2f} ± {result['ug_stat']:.2f} ± {result['ug_stop']:.2f} ug/cm^2 "
            f"(mass {mass:g} u)",
            f"   surface-energy approximation: [S]0 = {eps0:.1f} eV/1e15 cm^-2, "
            f"N*t = {nt_surface:.1f} x 1e15 /cm^2 ({100 * (nt_surface / nt - 1):+.1f}%)"]
        print(f"   {r['name']}: dE = {delta:.2f} ± {delta_err:.2f} keV ({reference}) -> "
              f"N*t = {nt:.1f} ± {nt_stat:.1f} ± {nt_stop:.1f} x 1e15 /cm^2 = {ug:.2f} ug/cm^2")
    if results:
        output_dir.mkdir(parents=True, exist_ok=True)
        path = output_dir / "thickness.txt"
        path.write_text("\n".join(lines) + "\n")
        print(f"   {_relative(path)}\n")
    return results


# =============================================================================
# 8. Run list and command line
# =============================================================================
RUN_OPTIONS = ("name", "rebin", "bins", "range", "target", "mass", "calibrate", "role",
               "layer", "blank")
RUN_ROLES = ("calibration", "thickness")  # role=; calibration is the default


def read_run_list(path):
    """
    Read a run list (Data/<experiment>/runs.txt). One run per line:
        file  fit_low fit_high  [plot_low plot_high]  [options]
    "auto" in place of fit_low fit_high gives an automatic window. Options
    are key=value words: name=..., rebin=N, for event-mode ROOT data
    bins=N and range=LOW:HIGH, and for the energy calibration target=<id>
    (mass_library.txt) or mass=<m2 in u>, and calibrate=no for a run that is
    shown as a cross-check but left out of the calibration fit. role= is
    calibration (default) or thickness: a thickness (sample) run is fitted
    and plotted but never used in the energy calibration. For the thickness:
    layer=<composition> (e.g. 13C, Ta2O5) and blank=<name of the blank run>.
    """
    path = Path(path)
    runs = []
    with open(path) as handle:
        for number, line in enumerate(handle, 1):
            fields = line.split("#", 1)[0].split()
            if not fields:
                continue
            options = dict(f.split("=", 1) for f in fields[1:] if "=" in f)
            rest = [f for f in fields[1:] if "=" not in f]
            unknown = set(options) - set(RUN_OPTIONS)
            try:
                if unknown:
                    raise ValueError(f"unknown option(s) {sorted(unknown)}")
                if rest and rest[0].lower() == "auto":
                    window, rest = None, rest[1:]
                elif len(rest) >= 2:
                    window, rest = (float(rest[0]), float(rest[1])), rest[2:]
                else:
                    window = None
                xlim = (float(rest[0]), float(rest[1])) if len(rest) >= 2 else None
                hist_range = (tuple(float(v) for v in options["range"].split(":"))
                              if "range" in options else None)
                if "mass" in options:
                    float(options["mass"])
                calibrate = options.get("calibrate", "yes").lower()
                if calibrate not in ("yes", "no"):
                    raise ValueError("calibrate= must be yes or no")
                role = options.get("role", "calibration").lower()
                if role not in RUN_ROLES:
                    raise ValueError(f"role= must be one of {', '.join(RUN_ROLES)}")
                runs.append({
                    "file": path.parent / fields[0], "label": options.get("name", fields[0]),
                    "run_list": path, "line": number,
                    "target": options.get("target"), "mass": options.get("mass"),
                    "calibrate": calibrate == "yes", "role": role,
                    "layer": options.get("layer"), "blank": options.get("blank"),
                    "window": window, "xlim": xlim,
                    "name": options.get("name"),
                    "rebin": int(options.get("rebin", 1)),
                    "nbins": int(options["bins"]) if "bins" in options else None,
                    "hist_range": hist_range,
                })
            except ValueError as exc:
                raise ValueError(f"{path}, line {number}: {line.strip()!r}: {exc}") from exc
    return runs


def find_run_lists(data_dir=DATA_DIR):
    """Data/runs.txt and every Data/<experiment>/runs.txt."""
    lists = [data_dir / "runs.txt"] if (data_dir / "runs.txt").exists() else []
    return lists + sorted(data_dir.glob("*/runs.txt"))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Plot RBS spectra and fit the backscattering edge (cliff).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("files", nargs="*",
                        help="histogram text files or ROOT files (file.root:object); "
                             "if none are given, the run lists are used")
    parser.add_argument("--runs", nargs="+",
                        help="run list(s); default: Data/runs.txt and Data/*/runs.txt")
    window_group = parser.add_mutually_exclusive_group()
    window_group.add_argument("--window", nargs=2, type=float, metavar=("LOW", "HIGH"),
                              help="fit window in channels (both ends included) for the files given")
    window_group.add_argument("--auto", action="store_true",
                              help="choose every fit window automatically (within --xlim)")
    parser.add_argument("--xlim", nargs=2, type=float, metavar=("LOW", "HIGH"),
                        help="channel range for the spectrum plots and the automatic edge search")
    parser.add_argument("--rebin", type=int, default=1, help="merge this many adjacent bins")
    parser.add_argument("--no-slope", action="store_true",
                        help="fix alpha = 0 (flat plateau, 4-parameter fit)")
    parser.add_argument("--alpha-max", type=float, default=None,
                        help="upper bound on alpha (e.g. 0 forbids a rising plateau)")
    parser.add_argument("--root-object", help="TH1 name or tree/branch[index] for ROOT files")
    parser.add_argument("--nbins", type=int, help="number of bins for event-mode ROOT data")
    parser.add_argument("--range", nargs=2, type=float, metavar=("LOW", "HIGH"), dest="hist_range",
                        help="histogram range for event-mode ROOT data")
    parser.add_argument("--ask", action="store_true",
                        help="ask again for beam, energy, angle and every run's target "
                             "(current values offered as defaults)")
    parser.add_argument("--no-prompt", action="store_true",
                        help="never ask; use setup.txt and runs.txt as they are")
    parser.add_argument("--log", action="store_true", help="log y axis for the spectrum plots")
    parser.add_argument("--no-fit", action="store_true", help="only plot the spectra")
    parser.add_argument("--show", action="store_true", help="also show the plots on screen")
    parser.add_argument("--plot-dir", default=str(PLOT_DIR))
    parser.add_argument("--output-dir", default=str(OUTPUT_DIR))
    return parser.parse_args(argv)


def analyse_runs(runs, args, plot_dir, output_dir, alpha_bounds, library=None):
    """Plot and fit a list of runs; write one results table for them."""
    plot_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for run in runs:
        spec = load_spectrum(run["file"], args.root_object, nbins=run["nbins"],
                             hist_range=run["hist_range"], rebin=run["rebin"], name=run["name"])
        plot_spectrum(spec, xlim=run["xlim"], log=args.log, show=args.show, plot_dir=plot_dir)
        print(f"{spec['name']}: {int(spec['counts'].sum())} counts in "
              f"{spec['channels'].size} channels")
        if args.no_fit:
            continue

        if run["window"] is not None and not args.auto:
            window, source = run["window"], "given"
        else:
            window, source = find_edge_window(spec, run["xlim"]), "auto"
        try:
            result = fit_cliff(spec, window, fit_slope=not args.no_slope,
                               alpha_bounds=alpha_bounds)
        except (RuntimeError, ValueError) as exc:
            print(f"   fit FAILED in window {window}: {exc}")
            continue

        row = result_row(spec, result, source)
        row["target_info"] = run_target(run, library) if library else None
        row["target"] = row["target_info"]["label"] if row["target_info"] else ""
        row["calibrate"] = run.get("calibrate", True)
        row["role"] = run.get("role", "calibration")
        row["layer"], row["blank"] = run.get("layer"), run.get("blank")
        rows.append(row)
        plot_cliff_fit(spec, result, show=args.show, plot_dir=plot_dir)
        p, e = result["params"], result["errors"]
        print(f"   window {window[0]:g}-{window[1]:g} ({source}): "
              f"x0 = {p[1]:.3f} ± {e[1]:.3f} ch, sigma = {p[2]:.3f} ± {e[2]:.3f} ch, "
              f"chi2/ndf = {result['chi2']:.1f}/{result['ndf']}"
              + (f"  [at bound: {', '.join(result['at_bound'])}]" if result["at_bound"] else ""))

    if rows:
        csv_path, txt_path = write_results(rows, output_dir, _provenance())
        print(f"Results: {csv_path}\n         {txt_path}")
    print(f"Plots:   {plot_dir}\n")
    return rows


def main(argv=None):
    args = parse_args(argv)

    import matplotlib
    if not args.show:
        matplotlib.use("Agg")  # write files only
    set_plot_style()

    alpha_bounds = (-np.inf, args.alpha_max if args.alpha_max is not None else np.inf)
    plot_dir, output_dir = Path(args.plot_dir), Path(args.output_dir)

    # Runs from the command line: results go straight into Plots/ and Outputs/.
    if args.files:
        runs = [{"file": f, "window": tuple(args.window) if args.window else None,
                 "xlim": tuple(args.xlim) if args.xlim else None, "name": None,
                 "rebin": args.rebin, "nbins": args.nbins,
                 "hist_range": tuple(args.hist_range) if args.hist_range else None}
                for f in args.files]
        return analyse_runs(runs, args, plot_dir, output_dir, alpha_bounds)

    # Run lists: Data/<experiment>/runs.txt -> Plots/<experiment>/, Outputs/<experiment>/.
    run_lists = [Path(p) for p in args.runs] if args.runs else find_run_lists()
    if not run_lists:
        sys.exit(f"no run lists found in {DATA_DIR}")
    library = read_mass_library() if MASS_LIBRARY.exists() else None
    if library is None:
        print(f"no {MASS_LIBRARY.name}: energy calibration not available\n")
    interactive = args.ask or (not args.no_prompt and sys.stdin.isatty())
    rows = []
    for run_list in run_lists:
        runs = read_run_list(run_list)
        setup_path = run_list.resolve().parent / SETUP_FILE
        if library is not None and interactive:
            if args.ask or not setup_path.exists():
                ask_setup(setup_path, library)
            ask_targets(runs, library, ask_all=args.ask)
            print()
        for run in runs:
            if args.xlim:
                run["xlim"] = tuple(args.xlim)
            if args.rebin > 1:
                run["rebin"] = args.rebin
        sub = run_list.resolve().parent.name
        sub = "" if run_list.resolve().parent == DATA_DIR else sub
        print(f"=== {run_list}")
        exp_rows = analyse_runs(runs, args, plot_dir / sub, output_dir / sub,
                                alpha_bounds, library)
        sources_path = run_list.resolve().parent / source_calibration.SOURCES_FILE
        cal = None
        if args.no_fit:
            pass
        elif sources_path.exists():
            cal = source_calibration.calibrate(sys.modules[__name__], sources_path,
                                               plot_dir / sub, output_dir / sub, show=args.show)
        elif library is not None:
            cal = energy_calibration(exp_rows, read_setup(setup_path), setup_path, library,
                                     f"{sub or 'Data'} energy calibration",
                                     plot_dir / sub, output_dir / sub, show=args.show)
        if cal is not None and library is not None:
            layer_thickness(exp_rows, cal, read_setup(setup_path), library, output_dir / sub)
        rows += exp_rows
    return rows


if __name__ == "__main__":
    main(sys.argv[1:])
