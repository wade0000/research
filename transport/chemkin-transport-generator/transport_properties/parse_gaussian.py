"""Focused Gaussian G4 log parsing for transport-property inputs."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Optional

import numpy as np


ATOMIC_SYMBOLS = {
    1: "H", 2: "He", 3: "Li", 4: "Be", 5: "B", 6: "C", 7: "N", 8: "O",
    9: "F", 10: "Ne", 11: "Na", 12: "Mg", 13: "Al", 14: "Si", 15: "P",
    16: "S", 17: "Cl", 18: "Ar", 19: "K", 20: "Ca", 21: "Sc", 22: "Ti",
    23: "V", 24: "Cr", 25: "Mn", 26: "Fe", 27: "Co", 28: "Ni", 29: "Cu",
    30: "Zn", 31: "Ga", 32: "Ge", 33: "As", 34: "Se", 35: "Br", 36: "Kr",
    37: "Rb", 38: "Sr", 39: "Y", 40: "Zr", 41: "Nb", 42: "Mo", 43: "Tc",
    44: "Ru", 45: "Rh", 46: "Pd", 47: "Ag", 48: "Cd", 49: "In", 50: "Sn",
    51: "Sb", 52: "Te", 53: "I", 54: "Xe", 55: "Cs", 56: "Ba", 57: "La",
    58: "Ce", 59: "Pr", 60: "Nd", 61: "Pm", 62: "Sm", 63: "Eu", 64: "Gd",
    65: "Tb", 66: "Dy", 67: "Ho", 68: "Er", 69: "Tm", 70: "Yb", 71: "Lu",
    72: "Hf", 73: "Ta", 74: "W", 75: "Re", 76: "Os", 77: "Ir", 78: "Pt",
    79: "Au", 80: "Hg", 81: "Tl", 82: "Pb", 83: "Bi", 84: "Po", 85: "At",
    86: "Rn", 87: "Fr", 88: "Ra", 89: "Ac", 90: "Th", 91: "Pa", 92: "U",
    93: "Np", 94: "Pu", 95: "Am", 96: "Cm", 97: "Bk", 98: "Cf", 99: "Es",
    100: "Fm", 101: "Md", 102: "No", 103: "Lr", 104: "Rf", 105: "Db",
    106: "Sg", 107: "Bh", 108: "Hs", 109: "Mt", 110: "Ds", 111: "Rg",
    112: "Cn", 113: "Nh", 114: "Fl", 115: "Mc", 116: "Lv", 117: "Ts",
    118: "Og",
}

ATOMIC_MASSES = {
    "H": 1.00784, "He": 4.002602, "C": 12.011, "N": 14.007, "O": 15.999,
    "F": 18.998403, "Ne": 20.1797, "P": 30.973762, "S": 32.06, "Cl": 35.45,
    "Ar": 39.948, "Br": 79.904, "I": 126.90447,
}

NUMBER_TOKEN = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][-+]?\d+)?"
NUMBER_RE = re.compile(NUMBER_TOKEN)
NUMBER_FULL_RE = re.compile(r"\s*" + NUMBER_TOKEN + r"\s*")


@dataclass
class GaussianStep:
    index: int
    route: str = ""
    normal_termination: bool = False
    charge: Optional[int] = None
    multiplicity: Optional[int] = None
    geometries: list[list[tuple[str, float, float, float]]] = field(default_factory=list)
    dipoles: list[float] = field(default_factory=list)
    polarizabilities: list[list[float]] = field(default_factory=list)
    isotropic_polarizabilities: list[float] = field(default_factory=list)
    frequencies: list[float] = field(default_factory=list)


@dataclass
class GaussianResult:
    steps: list[GaussianStep]
    geometry: Optional[list[tuple[str, float, float, float]]]
    geometry_route: str
    frequency_route: str
    charge: Optional[int]
    multiplicity: Optional[int]
    dipole_debye: Optional[float]
    polarizability_au: Optional[list[float]]
    isotropic_polarizability_au: Optional[float]
    frequencies_cm1: list[float]
    normal_termination: bool
    warnings: list[str] = field(default_factory=list)

    @property
    def formula(self) -> str:
        if not self.geometry:
            return ""
        counts: dict[str, int] = {}
        for symbol, *_ in self.geometry:
            counts[symbol] = counts.get(symbol, 0) + 1
        order = []
        if "C" in counts:
            order.append("C")
            if "H" in counts:
                order.append("H")
        order.extend(sorted(element for element in counts if element not in order))
        return "".join(element + (str(counts[element]) if counts[element] != 1 else "")
                       for element in order)

    @property
    def polarizability_angstrom3(self) -> Optional[float]:
        if not self.polarizability_au:
            return None
        isotropic_au = sum(self.polarizability_au[index] for index in (0, 2, 5)) / 3.0
        return isotropic_au * 0.148185


def _float_values(text: str) -> list[float]:
    return [float(token.replace("D", "E").replace("d", "e"))
            for token in NUMBER_RE.findall(text)]


def _parse_six_values(text: str) -> Optional[list[float]]:
    for width in range(5, 15):
        for offset in range(width):
            if text[:offset].strip():
                continue
            body = text[offset:]
            chunks = [body[index * width:(index + 1) * width] for index in range(6)]
            remainder = body[6 * width:]
            if len(chunks) != 6 or remainder.strip():
                continue
            if all(NUMBER_FULL_RE.fullmatch(chunk) for chunk in chunks):
                return [
                    float(NUMBER_RE.search(chunk).group(0).replace("D", "E").replace("d", "e"))
                    for chunk in chunks
                ]
    values = _float_values(text)
    if len(values) == 6:
        return values
    return None


def _parse_geometry(lines: list[str], start: int) -> Optional[list[tuple[str, float, float, float]]]:
    geometry: list[tuple[str, float, float, float]] = []
    table_started = False
    for line in lines[start + 1:]:
        if set(line.strip()) <= {"-"} and line.strip():
            if table_started:
                break
            continue
        columns = line.split()
        if len(columns) >= 6 and columns[0].isdigit() and columns[1].isdigit():
            atomic_number = int(columns[1])
            symbol = ATOMIC_SYMBOLS.get(atomic_number)
            if symbol is None:
                return None
            try:
                xyz = tuple(float(value.replace("D", "E")) for value in columns[-3:])
            except ValueError:
                return None
            geometry.append((symbol, xyz[0], xyz[1], xyz[2]))
            table_started = True
        elif table_started:
            break
    return geometry or None


def _route_for_step(lines: list[str]) -> str:
    for index, line in enumerate(lines):
        if line.lstrip().startswith("#"):
            route_parts = [line.strip()]
            for continuation in lines[index + 1:]:
                stripped = continuation.strip()
                if stripped and set(stripped) <= {"-"}:
                    break
                if stripped:
                    route_parts.append(stripped)
            return " ".join(route_parts)
    return ""


def _parse_step(index: int, text: str) -> GaussianStep:
    lines = text.splitlines()
    step = GaussianStep(
        index=index,
        route=_route_for_step(lines),
        normal_termination="Normal termination of Gaussian" in text,
    )
    charge_match = re.search(r"\bCharge\s*=\s*(-?\d+)\s+Multiplicity\s*=\s*(\d+)", text)
    if charge_match:
        step.charge = int(charge_match.group(1))
        step.multiplicity = int(charge_match.group(2))

    for line_index, line in enumerate(lines):
        if "Standard orientation:" in line:
            geometry = _parse_geometry(lines, line_index)
            if geometry:
                step.geometries.append(geometry)

        if "Dipole moment (field-independent basis, Debye)" in line:
            for following in lines[line_index + 1:line_index + 5]:
                total = re.search(r"\bTot\s*=\s*(" + NUMBER_TOKEN + r")", following)
                if total:
                    step.dipoles.append(float(total.group(1).replace("D", "E").replace("d", "e")))
                    break

        if "Exact polarizability:" in line:
            values = _parse_six_values(line.split("Exact polarizability:", 1)[1])
            if values is not None:
                step.polarizabilities.append(values)

        if "Isotropic polarizability" in line and "Bohr**3" in line:
            before_units = line.split("Bohr**3", 1)[0]
            values = _float_values(before_units)
            if values:
                step.isotropic_polarizabilities.append(values[-1])

        if re.search(r"\bFrequencies\s*-{2,}", line):
            marker = re.search(r"\bFrequencies\s*-{2,}", line)
            if marker:
                step.frequencies.extend(_float_values(line[marker.end():]))
    return step


def split_gaussian_steps(text: str) -> list[GaussianStep]:
    """Split Link1 jobs and parse each job's route and observable output."""
    pieces = re.split(
        r"(?m)^\s*Link1:\s*Proceeding to internal job step number\s+\d+.*$",
        text,
    )
    return [_parse_step(index, piece) for index, piece in enumerate(pieces, start=1)]


def geometry_index(
    geometry: list[tuple[str, float, float, float]],
) -> tuple[Optional[int], Optional[float], bool]:
    """Return CHEMKIN geometry index, Imin/Imax, and borderline status."""
    if not geometry:
        return None, None, False
    if len(geometry) == 1:
        return 0, 0.0, False
    if len(geometry) == 2:
        return 1, 0.0, False

    masses = []
    coordinates = []
    for symbol, x, y, z in geometry:
        if symbol not in ATOMIC_MASSES:
            return None, None, False
        masses.append(ATOMIC_MASSES[symbol])
        coordinates.append((x, y, z))
    mass_array = np.asarray(masses, dtype=float)
    coordinate_array = np.asarray(coordinates, dtype=float)
    center = np.average(coordinate_array, axis=0, weights=mass_array)
    centered = coordinate_array - center
    inertia = np.zeros((3, 3), dtype=float)
    for mass, (x, y, z) in zip(mass_array, centered):
        inertia += mass * (np.dot((x, y, z), (x, y, z)) * np.eye(3) -
                           np.outer((x, y, z), (x, y, z)))
    moments = np.linalg.eigvalsh(inertia)
    largest = float(moments[-1])
    ratio = max(0.0, float(moments[0])) / largest if largest else 0.0
    return (1 if ratio < 1e-3 else 2), ratio, 1e-4 <= ratio <= 1e-2


def parse_gaussian(text: str) -> GaussianResult:
    steps = split_gaussian_steps(text)
    warnings: list[str] = []
    if not steps:
        return GaussianResult([], None, "", "", None, None, None, None, None, [],
                              False, ["no_gaussian_steps"])

    geometry_step = steps[0]
    geometry = geometry_step.geometries[-1] if geometry_step.geometries else None
    frequency_step = next(
        (step for step in steps
         if "B3LYP" in step.route.upper() and "FREQ" in step.route.upper()),
        None,
    )
    if frequency_step is None:
        warnings.append("b3lyp_frequency_step_missing")
        dipole = None
        polarizability = None
        isotropic = None
        frequencies: list[float] = []
        frequency_route = ""
    else:
        dipole = frequency_step.dipoles[-1] if frequency_step.dipoles else None
        polarizability = (
            frequency_step.polarizabilities[-1]
            if frequency_step.polarizabilities else None
        )
        isotropic = (
            frequency_step.isotropic_polarizabilities[-1]
            if frequency_step.isotropic_polarizabilities else None
        )
        frequencies = frequency_step.frequencies
        frequency_route = frequency_step.route
        if dipole is None:
            warnings.append("b3lyp_dipole_missing")
        if polarizability is None:
            warnings.append("exact_polarizability_missing")

    if geometry is None:
        warnings.append("optimized_geometry_missing")
    if geometry_step.charge is None or geometry_step.multiplicity is None:
        warnings.append("charge_or_multiplicity_missing")

    for step in steps:
        if not step.normal_termination:
            warnings.append(f"step_{step.index}_abnormal_or_incomplete_termination")
    normal = all(step.normal_termination for step in steps)
    if not normal:
        warnings.append("composite_job_not_fully_normal")

    if any(value < 0 for value in frequencies):
        warnings.append("imaginary_frequencies")
    if polarizability and isotropic is not None:
        exact_iso = sum(polarizability[index] for index in (0, 2, 5)) / 3.0
        if abs(exact_iso - isotropic) > max(0.05, 0.01 * abs(exact_iso)):
            warnings.append("polarizability_isotropic_crosscheck_mismatch")
    if geometry_step.charge not in (None, 0):
        warnings.append("ion_dipole_origin_dependent")
    return GaussianResult(
        steps=steps,
        geometry=geometry,
        geometry_route=geometry_step.route,
        frequency_route=frequency_route,
        charge=geometry_step.charge,
        multiplicity=geometry_step.multiplicity,
        dipole_debye=dipole,
        polarizability_au=polarizability,
        isotropic_polarizability_au=isotropic,
        frequencies_cm1=frequencies,
        normal_termination=normal,
        warnings=warnings,
    )
