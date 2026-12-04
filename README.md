# nk_simulation

Prediction of the refractive index `n` and extinction coefficient `k` of thin
films on a single-layer substrate from reflection/transmission (R/T)
spectroscopy and/or ellipsometry (ψ, Δ) data.

The optical response is calculated with the transfer-matrix method. A copy of
the `tmm` package by Steven Byrnes is bundled in `tmm/`; it is third-party code
and is not modified by this project.

## Requirements

- Python 3.9 or newer
- numpy, scipy, PyQt5, pyqtgraph

Install the dependencies with:

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux / macOS
pip install -r requirements.txt
```

## Running the GUI

```bash
python GUI.py
```

The GUI can be started from any working directory; data files and the helpbook
are resolved relative to the repository.

## Input data

All files are `.csv` with `;` as separator, `.` as decimal separator and no
header unless stated otherwise.

| Data | Columns |
|---|---|
| R/T measurement | `wavelength [nm] ; T [-] ; R [-]` |
| Ellipsometry measurement | first row: incidence angles; then `wavelength [nm] ; psi(θ1) ; delta(θ1) ; psi(θ2) ; ...` |
| Substrate n/k | `wavelength [nm] ; n ; k` |

Example files are in `CSV for python/`; substrate data are in
`CSV for python/Substrate/`.

## Models

The dielectric function of the film can be described by:

- Tauc-Lorentz (`fit_TL.py`), optionally with Drude term (`fit_TLD.py`)
- Cauchy (`fit_cauchy.py`)
- Sellmeier (`fit_sellmeier.py`)

An optional Bruggeman effective-medium layer models surface roughness. The
forward calculation used for the result plots is in `Calculation.py`; the
dielectric functions themselves are in `dielectric_models.py`.

## Project layout

```
GUI.py                 PyQt5 application and fitting workflow
Calculation.py         forward R/T and ellipsometry model
dielectric_models.py   Tauc-Lorentz, Drude, Cauchy and Sellmeier functions
fit_TL.py              Tauc-Lorentz fit residuals
fit_TLD.py             Tauc-Lorentz + Drude fit residuals
fit_cauchy.py          Cauchy fit residuals
fit_sellmeier.py       Sellmeier fit residuals
load_data.py           CSV loaders and interpolation helpers
pyqt5/                 Qt Designer files for the GUI
tmm/                   bundled transfer-matrix package (third-party)
CSV for python/        example measurements and substrate n/k data
pdf for python/        Helpbook.pdf
pictures/              model sketch
tests/                 regression tests
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```
