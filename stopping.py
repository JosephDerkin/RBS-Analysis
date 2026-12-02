"""
stopping.py -- electronic stopping cross sections for rbs_analysis.py.

Proton stopping per element from SRIM-2013 (stopping_library.txt). Helium (and
other light ions) are scaled from protons at equal velocity with the
Ziegler-Biersack-Littmark (ZBL) effective charge, the method SRIM uses:

    S_ion(E) = S_p(E * m_p / m_ion) * (Z_ion * gamma)^2

For 4He, gamma^2 = 1 - exp(-sum_i c_i a^i), a = ln(E / keV per u), times the
correction (1 + (0.007 + 0.00005 Z2) exp(-(7.6 - a)^2))^2 (Ziegler, Biersack and
Littmark, The Stopping and Range of Ions in Solids, 1985).

Units: E in keV, S in eV per 1e15 atoms/cm^2. Compounds: Bragg additivity,
S = sum_i n_i S_i per molecule (or per atom with fractions n_i summing to 1).
"""

import re
from pathlib import Path

import numpy as np

LIBRARY = Path(__file__).resolve().parent / "stopping_library.txt"
PROTON_MASS_U = 1.007276
HE_EFFECTIVE_CHARGE = (0.2865, 0.1266, -0.001429, 0.02402, -0.01135, 0.001475)

_tables = None


def read_library(path=LIBRARY):
    """{symbol: {"Z", "mass", "energy" (keV), "stopping"}} from stopping_library.txt."""
    tables, current = {}, None
    with open(path) as handle:
        for line in handle:
            text = line.split("#", 1)[0]
            if not text.strip():
                continue
            fields = text.split()
            if not line[0].isspace():
                z, symbol, mass = int(fields[0]), fields[1], float(fields[2])
                current = {"Z": z, "mass": mass, "energy": [], "stopping": []}
                tables[symbol] = current
            else:
                current["energy"].append(float(fields[0]))
                current["stopping"].append(float(fields[1]))
    for t in tables.values():
        t["energy"], t["stopping"] = np.array(t["energy"]), np.array(t["stopping"])
    return tables


def element(symbol):
    global _tables
    if _tables is None:
        _tables = read_library()
    if symbol not in _tables:
        raise ValueError(f"element {symbol!r} not in {LIBRARY.name}")
    return _tables[symbol]


def proton_stopping(symbol, energy_keV):
    """SRIM-2013 proton stopping in one element (log-log interpolation)."""
    t = element(symbol)
    e = np.clip(np.asarray(energy_keV, float), t["energy"][0], t["energy"][-1])
    return np.exp(np.interp(np.log(e), np.log(t["energy"]), np.log(t["stopping"])))


def helium_stopping(symbol, energy_keV, m_ion=4.002602):
    """4He stopping in one element: proton stopping at equal velocity x ZBL He charge."""
    z2 = element(symbol)["Z"]
    e = np.asarray(energy_keV, float)
    per_u = np.maximum(e / m_ion, 1.0)
    a = np.log(per_u)
    poly = sum(c * a ** i for i, c in enumerate(HE_EFFECTIVE_CHARGE))
    gamma2 = 1.0 - np.exp(-np.minimum(30.0, poly))
    corr = 1.0 + (0.007 + 0.00005 * z2) * np.exp(-(7.6 - np.maximum(0.0, a)) ** 2)
    return proton_stopping(symbol, per_u * PROTON_MASS_U) * 4.0 * gamma2 * corr ** 2


def parse_composition(text):
    """
    'C' -> {'C': 1}; '13C' -> {'C': 1} (stopping does not depend on the isotope);
    'Ta2O5' -> {'Ta': 2, 'O': 5}. Returns {symbol: number of atoms}.
    """
    parts = re.findall(r"(\d*)([A-Z][a-z]?)([\d.]*)", text)
    if not parts or "".join("".join(p) for p in parts) != text:
        raise ValueError(f"cannot read the composition {text!r} (e.g. C, 13C, Ta2O5)")
    comp = {}
    for _, symbol, count in parts:
        element(symbol)
        comp[symbol] = comp.get(symbol, 0.0) + (float(count) if count else 1.0)
    return comp


def stopping(composition, energy_keV, ion="4He"):
    """
    Stopping per molecule of a composition ({symbol: n} or a formula string),
    eV per 1e15 molecules/cm^2 (per atom for a single element).
    """
    if isinstance(composition, str):
        composition = parse_composition(composition)
    if ion == "4He":
        one = helium_stopping
    elif ion in ("1H", "p"):
        one = proton_stopping
    else:
        raise ValueError(f"stopping for ion {ion!r} not available (4He, 1H)")
    return sum(n * one(sym, energy_keV) for sym, n in composition.items())


def layer_mass(text):
    """Mass per molecule in u: isotope mass number if given ('13C' -> 13), else natural."""
    total = 0.0
    for a, symbol, count in re.findall(r"(\d*)([A-Z][a-z]?)([\d.]*)", text):
        n = float(count) if count else 1.0
        total += n * (float(a) if a else element(symbol)["mass"])
    return total


if __name__ == "__main__":                 # quick table
    for sym in ("C", "Ta", "Au"):
        print(sym, " ".join(f"{e:g}:{helium_stopping(sym, e):.1f}" for e in (400, 1000, 1600, 2000)))
