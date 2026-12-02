# RBS-Analysis

General-purpose tool for Rutherford backscattering (RBS) spectra: plot the spectra, fit the
backscattering edges ("cliffs") to get the edge position x0 and the resolution σ, and turn the
edges of known targets into an energy calibration of the detector.

The edge fit and the calibration work for any target type. The tool is aimed at the targets used
in nuclear-reaction measurements, a target layer on a thick (stopping) backing, whose thickness
will be determined following Sargood (next feature, see the write-up): D. G. Sargood,
*Charged particle reaction cross sections and nucleosynthesis*, Phys. Rep. **93**, 61 (1982),
Section 6.2.2, [doi:10.1016/0370-1573(82)90079-5](https://doi.org/10.1016/0370-1573(82)90079-5).

| path | what |
|---|---|
| `rbs_analysis.py` | the program: read spectra, plot them, fit the edges, energy calibration |
| `mass_library.txt` | beam and target masses for the kinematic factor, with a call number (id) per target |
| `stopping.py`, `stopping_library.txt` | stopping powers for the thickness: SRIM-2013 proton tables for all elements, scaled to ⁴He (ZBL effective charge) |
| `source_calibration.py` | helper called by `rbs_analysis.py`: energy calibration from alpha-source peaks for an experiment with a `sources.txt` |
| `Data/<experiment>/` | the run list `runs.txt` and the beam setup `setup.txt` of one experiment (optional: `sources.txt` for an alpha-source calibration), with its spectra; in an experiment that has both kinds of run, `calibration/` (energy-calibration standards) and `samples/` (runs to be analysed, e.g. for thickness) |
| `Plots/<experiment>/` | `<run>.png` (spectrum) and `<run>_fitted.png` (fit); created when you run |
| `Outputs/<experiment>/` | `cliff_fit_results.csv` (every number), `cliff_fit_summary.txt` (readable table), `energy_calibration.txt/.csv`; created when you run |
| `Docs/` | write-up `RBS_cliff_fit_method.pdf`, its source, `rbs.zip` for Overleaf, build scripts |

## Installation

You need git (Mac: type `git` in Terminal and accept the offer to install the Command Line
Tools, or run `xcode-select --install`; Windows: Git for Windows from git-scm.com; Linux:
your package manager) and Python 3. Without git, use **Code > Download ZIP** on the GitHub
page instead of `git clone` (you then download again to update).

```bash
git clone https://github.com/JosephDerkin/RBS-Analysis.git
cd RBS-Analysis
pip install numpy scipy matplotlib uproot     # uproot only for ROOT files
python rbs_analysis.py                        # runs the example data
```

Update later with `git pull` inside the folder. `Plots/` and `Outputs/` are not tracked by git,
so running the program never conflicts with an update; compare your example results with the
tables in the write-up. To keep your own changes on GitHub, fork the repository and clone your
fork; suggestions back are welcome as pull requests or issues.

## Input

* **Histogram text files**: one row per channel, `channel counts` (optionally a third column
  with errors), or a single column of counts.
* **ROOT files**: `file.root:name` for a TH1 histogram, or `file.root:tree/branch[i]` for
  event-by-event data (element `i` of an array branch). Event data are histogrammed with one bin
  per unit of the recorded value unless `bins=` / `range=` are given.
* **Run list** `Data/<experiment>/runs.txt`, one run per line:

  ```
  file   fit_low fit_high   [plot_low plot_high]   [options]
  ```

  `auto` in place of the fit window lets the program choose it. Options: `name=...`, `rebin=N`,
  `bins=N`, `range=LOW:HIGH`, and for the calibration `target=ID` (from `mass_library.txt`) or
  `mass=M2` (target mass in u), and `calibrate=no` for a cross-check run, and `role=` (see below). Windows and plot ranges are in the x units of each spectrum
  (channels of a text file, bin centres of a TH1, recorded values of event data).
* **Run roles**: `role=calibration` (the default) or `role=thickness`. A thickness run is a sample
  (for example a thin layer on a thick backing): it is fitted and plotted like any other run, but is
  never used in the energy calibration and is not asked for a target.
* **Layer thickness (draft)**: a thickness run with `layer=COMPOSITION` (e.g. `13C`, `Ta2O5`),
  `target=ID` (its backing edge) and `blank=NAME` (the bare-backing run) gets the areal density of
  its layer from the shift of the backing edge below the blank's: the energy loss is integrated
  through the layer on the way in and out with SRIM-2013 stopping powers (`stopping.py`). Without
  `blank=` the shift is taken from K·E0. Target tilt: `tilt` in `setup.txt` (default 0).
  Results: `Outputs/<experiment>/thickness.txt`.
* **Alpha-source calibration**: an experiment folder with a `sources.txt` (alpha lines and the peaks
  to fit, with windows, plot ranges and binning) is calibrated from those peaks instead of from
  target edges; plot `Plots/<experiment>/source_calibration.png`. File paths in `runs.txt` are relative to its folder, so a run in a
  subfolder is written `samples/run33.root:Data_R/Energy`.
* **Beam setup** `Data/<experiment>/setup.txt`: beam (default `4He`), beam energy in MeV and
  scattering angle in degrees. Leave a value empty if it is not known.

## Energy calibration

For every run with a target, the fitted edge x0 is paired with its energy K·E0 (K from the beam
mass, the target mass and the angle), and a straight line E = gain·x0 + offset is fitted. Results:
`Outputs/<experiment>/energy_calibration.txt` and `.csv` (gain, offset, residuals, and each
run's resolution σ and FWHM in keV) and `Plots/<experiment>/energy_calibration.png`.

You don't have to edit the files by hand: when you run the program in a terminal and an
experiment has no `setup.txt`, it asks for the beam, energy and angle, and for every run without a
target it prints the mass library and asks for an id (or a mass). The answers are saved in
`setup.txt` and `runs.txt`, so you are asked only once; `--ask` asks again, `--no-prompt` never
asks. If something is missing (no energy, no targets, or fewer than two different target edges)
the fits still run, and the calibration is skipped with a message that says what to add.

**Mass library.** `mass_library.txt` has a `[beams]` section (4He, 1H, 2H, 3He) and a `[targets]`
section, one line per edge: `id  mass(u)  name  note`. Masses are AME2020 atomic masses, natural
abundances from IUPAC. Each line is the element or isotope whose edge the fit measures: a heavy
natural element with unresolved isotopes uses the abundance-weighted mass (Cu); light elements
with resolved isotope edges use the isotope of the highest edge (B: 11B); a compound uses the
element whose edge is fitted (`LiF:F`, `BeO:O`), normally the heaviest. To add a target, copy a
line, give it a new id and its mass, and use `target=<id>` in `runs.txt`.

Use only runs with the same x axis (same electronics and binning) in one calibration.

**Calibration standards** must have a clean surface, so that the edge lies exactly at K·E0:
evaporated films (Au, Cu) or thin foils (C). Do not calibrate with a thick backing such as a Ta
reaction-target backing: surface oxide and carbon build-up lower its edge, and in a thickness
measurement the backing edge is the quantity being measured. Leave such a run without a target, or
mark it `calibrate=no`: it is then fitted and shown in the calibration plot as a cross-check (its
residual is the shift of its edge), but not used in the line fit.

## Usage

```bash
python rbs_analysis.py                    # every Data/<experiment>/runs.txt
python rbs_analysis.py --runs Data/Experiment_2/runs.txt
python rbs_analysis.py Data/Experiment_1/run_1.txt --window 296 330
python rbs_analysis.py Data/Experiment_1/run_*.txt --auto --xlim 0 350
python rbs_analysis.py "spectrum.root:dir/hist" --rebin 8 --auto
python rbs_analysis.py "events.root:tree/branch[4]" --nbins 8192 --range 0 30000 --auto
python rbs_analysis.py --ask                       # re-enter beam, energy, angle and targets
python rbs_analysis.py --help
```

Files given on the command line write to `Plots/` and `Outputs/` directly (no energy calibration:
that needs a run list). Add `--show` for
interactive windows. Plot sizes: `FONT_SIZE`, `LABEL_SIZE`, `FIGSIZE`, `DATA_STYLE` at the top of
`rbs_analysis.py`. From python or a notebook:

```python
import rbs_analysis as rbs
spec = rbs.load_spectrum("Data/Experiment_1/run_1.txt")
result = rbs.fit_cliff(spec, window=(296, 330))
rbs.plot_cliff_fit(spec, result)
```

## Example data

* **Experiment_1**: energy-calibration standards, 2.2 MeV ⁴He, detector at 168°, 1024 channels.
  run_1 Au film and run_2 natural Cu film on a light substrate, run_3 self-supporting natural C
  foil (transmission target). Energy calibration: gain 6.407 keV/ch, offset 32.2 keV,
  χ² = 0.9 for 1 degree of freedom.
* **Experiment_2**: self-supporting Au foil (run008) from a 16-bit digitizer, in three formats:
  `run008.txt` (8192 channels), `run008_histos.root` (TH1, one bin per ADC unit) and
  `run008_raw.root` (event-by-event tree). With the binning in `runs.txt` the text file and the
  tree give the identical fit. Beam energy and angle are not known and all three runs are the
  same Au edge, so this example shows the "calibration skipped" message.
* **Experiment_3**: thin ¹³C layer on a thick Ta backing (`samples/run33.root`) and the blank Ta
  backing (`samples/run35.root`), 1987 keV ⁴He, detector at 136°. Event-by-event CoMPASS files
  (tree `Data_R`, branch `Energy`). No calibration standards were measured; `sources.txt`
  calibrates from a mixed ¹⁴⁸Gd + ²⁴¹Am alpha source (`calibration/run36.root`). The Ta edge of the
  covered sample lies 37.8 ± 0.8 keV below the blank's: 576 ± 13 (stat.) ± 29 (stopping)
  × 10¹⁵ ¹³C/cm² = 12.4 µg/cm² (draft).

## Write-up and Overleaf

```bash
python rbs_analysis.py                       # makes the example plots used in the write-up
cd Docs && ./build_docs.sh [path/to/python]  # figures, PDF (if pdflatex exists) and rbs.zip
```

`build_docs.sh` needs a python with matplotlib and scipy; if `python3` on your path has none
(e.g. on a Mac where DataSpell uses its own environment), pass that interpreter's path.

Round trip with Overleaf: upload `Docs/rbs.zip` (New Project > Upload Project). After editing,
download the source (Menu > Download > Source) and run
`Docs/import_overleaf.sh ~/Downloads/<project>.zip`; it copies the `.tex` and figures back into
`Docs/`, after which you commit and push as usual.

## License

MIT, see `LICENSE`.
