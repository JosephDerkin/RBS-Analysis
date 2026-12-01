# RBS-Analysis

General-purpose tool for Rutherford backscattering (RBS) spectra: plot the spectra and fit the
backscattering edges ("cliffs") to get the edge position x0 and the resolution σ. The edge
positions are the input to an energy calibration (write-up, Section 6).

| path | what |
|---|---|
| `rbs_analysis.py` | the program: read spectra, plot them, fit the edge |
| `Data/<experiment>/` | spectra and the run list `runs.txt` of one experiment |
| `Plots/<experiment>/` | `<run>.png` (spectrum) and `<run>_fitted.png` (fit); created when you run |
| `Outputs/<experiment>/` | `cliff_fit_results.csv` (every number), `cliff_fit_summary.txt` (readable table); created when you run |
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
  `bins=N`, `range=LOW:HIGH`. Windows and plot ranges are in the x units of each spectrum
  (channels of a text file, bin centres of a TH1, recorded values of event data).

## Usage

```bash
python rbs_analysis.py                    # every Data/<experiment>/runs.txt
python rbs_analysis.py --runs Data/Experiment_2/runs.txt
python rbs_analysis.py Data/Experiment_1/run_1.txt --window 265 320
python rbs_analysis.py Data/Experiment_1/run_*.txt --auto --xlim 0 350
python rbs_analysis.py "spectrum.root:dir/hist" --rebin 8 --auto
python rbs_analysis.py "events.root:tree/branch[4]" --nbins 8192 --range 0 30000 --auto
python rbs_analysis.py --help
```

Files given on the command line write to `Plots/` and `Outputs/` directly. Add `--show` for
interactive windows. Plot sizes: `FONT_SIZE`, `LABEL_SIZE`, `FIGSIZE`, `DATA_STYLE` at the top of
`rbs_analysis.py`. From python or a notebook:

```python
import rbs_analysis as rbs
spec = rbs.load_spectrum("Data/Experiment_1/run_1.txt")
result = rbs.fit_cliff(spec, window=(265, 320))
rbs.plot_cliff_fit(spec, result)
```

## Example data

* **Experiment_1**: 2.2 MeV ⁴He, detector at 168°, 1024 channels. run_1 thick Ta (stopping
  target), run_2 Au film and run_3 natural Cu film on a light substrate, run_4 self-supporting
  natural C foil (transmission target).
* **Experiment_2**: self-supporting Au foil (run008) from a 16-bit digitizer, in three formats:
  `run008.txt` (8192 channels), `run008_histos.root` (TH1, one bin per ADC unit) and
  `run008_raw.root` (event-by-event tree). With the binning in `runs.txt` the text file and the
  tree give the identical fit.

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
