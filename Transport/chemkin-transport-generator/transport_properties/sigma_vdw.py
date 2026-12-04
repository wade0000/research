"""Bondi-sphere volumes and transport.dat-calibrated sigma estimates."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Iterable, Optional

import numpy as np


BONDI_RADII_ANGSTROM = {
    "H": 1.20, "C": 1.70, "N": 1.55, "O": 1.52, "F": 1.47, "P": 1.80,
    "S": 1.80, "Cl": 1.75, "Ar": 1.88, "Br": 1.85, "I": 1.98,
}


@dataclass
class SigmaFit:
    slope: float
    intercept: float
    n: int
    mean_absolute_error: float
    max_absolute_error: float
    leave_one_out_mae: float
    volume_min: float
    volume_max: float
    elements: frozenset[str]


def _sphere_intersection_volume(r1: float, r2: float, distance: float) -> float:
    if distance >= r1 + r2:
        return 0.0
    if distance <= abs(r1 - r2):
        return 4.0 * math.pi * min(r1, r2) ** 3 / 3.0
    return (
        math.pi * (r1 + r2 - distance) ** 2
        * (distance * distance + 2.0 * distance * (r1 + r2)
           - 3.0 * (r1 - r2) ** 2)
        / (12.0 * distance)
    )


def sphere_union_volume(
    spheres: Iterable[tuple[tuple[float, float, float], float]],
    tolerance: float = 0.01,
    initial_step: float = 0.5,
    minimum_step: float = 0.0625,
) -> tuple[float, float]:
    """Estimate union volume in A^3, refining a fixed grid to the tolerance."""
    items = list(spheres)
    if not items:
        raise ValueError("at least one sphere is required")
    if any(radius <= 0 for _, radius in items):
        raise ValueError("sphere radii must be positive")
    if len(items) == 1:
        return 4.0 * math.pi * items[0][1] ** 3 / 3.0, 0.0
    if len(items) == 2:
        (c1, r1), (c2, r2) = items
        distance = math.dist(c1, c2)
        volume = (
            4.0 * math.pi * (r1 ** 3 + r2 ** 3) / 3.0
            - _sphere_intersection_volume(r1, r2, distance)
        )
        return volume, 0.0

    centers = np.asarray([center for center, _ in items], dtype=float)
    radii = np.asarray([radius for _, radius in items], dtype=float)
    lower = np.min(centers - radii[:, None], axis=0)
    upper = np.max(centers + radii[:, None], axis=0)
    step = initial_step
    previous: Optional[float] = None
    while True:
        axes = [np.arange(lower[i] + step / 2, upper[i], step) for i in range(3)]
        occupied = 0
        x_values = axes[0]
        y_values = axes[1]
        for z in axes[2]:
            xx, yy = np.meshgrid(x_values, y_values, indexing="ij")
            slab = np.zeros(xx.shape, dtype=bool)
            for center, radius in zip(centers, radii):
                distance_squared = (
                    (xx - center[0]) ** 2 + (yy - center[1]) ** 2
                    + (z - center[2]) ** 2
                )
                slab |= distance_squared <= radius * radius
            occupied += int(np.count_nonzero(slab))
        volume = occupied * step ** 3
        if previous is not None and abs(volume - previous) / volume < tolerance:
            return volume, abs(volume - previous) / volume
        if step <= minimum_step:
            error = (abs(volume - previous) / volume if previous is not None else math.inf)
            return volume, error
        previous = volume
        step /= 2.0


def geometry_vdw_volume(
    geometry: list[tuple[str, float, float, float]],
    **grid_options: float,
) -> tuple[Optional[float], Optional[float], list[str]]:
    spheres = []
    warnings = []
    for symbol, x, y, z in geometry:
        radius = BONDI_RADII_ANGSTROM.get(symbol)
        if radius is None:
            warnings.append(f"bondi_radius_missing_{symbol}")
            continue
        spheres.append(((x, y, z), radius))
    if warnings:
        return None, None, warnings
    volume, error = sphere_union_volume(spheres, **grid_options)
    if error > 0.01:
        warnings.append("vdw_volume_grid_not_converged_to_1pct")
    return volume, error, warnings


def parse_transport_dat(path: str) -> dict[str, float]:
    """Read CHEMKIN transport records as name -> sigma (A)."""
    records: dict[str, float] = {}
    with open(path, encoding="utf-8", errors="replace") as stream:
        for line in stream:
            stripped = line.strip()
            if not stripped or stripped.startswith("!") or stripped.startswith("#"):
                continue
            fields = stripped.split("!", 1)[0].split()
            if len(fields) >= 4:
                try:
                    sigma_value = float(fields[3])
                    if math.isfinite(sigma_value) and sigma_value > 0:
                        records[fields[0].casefold()] = sigma_value
                    continue
                except ValueError:
                    pass
            try:
                name = line[:18].strip()
                sigma = float(line[30:40].strip())
            except ValueError:
                if len(fields) < 4:
                    continue
                name = fields[0]
                try:
                    sigma = float(fields[3])
                except ValueError:
                    continue
            if name and math.isfinite(sigma) and sigma > 0:
                records[name.casefold()] = sigma
    return records


def _rdkit_geometry(smiles: str, seed: int = 1701) -> tuple[list[tuple[str, float, float, float]], bool]:
    from rdkit import Chem
    from rdkit.Chem import AllChem

    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError(f"RDKit could not parse SMILES {smiles!r}")
    closed_shell = all(atom.GetNumRadicalElectrons() == 0 for atom in molecule.GetAtoms())
    if any(atom.GetFormalCharge() != 0 for atom in molecule.GetAtoms()):
        closed_shell = False
    molecule = Chem.AddHs(molecule)
    status = AllChem.EmbedMolecule(molecule, randomSeed=seed)
    if status != 0:
        raise ValueError("RDKit 3D embedding failed")
    if AllChem.MMFFHasAllMoleculeParams(molecule):
        AllChem.MMFFOptimizeMolecule(molecule)
    elif AllChem.UFFHasAllMoleculeParams(molecule):
        AllChem.UFFOptimizeMolecule(molecule)
    else:
        raise ValueError("RDKit has no MMFF or UFF parameters for this reference")
    conformer = molecule.GetConformer()
    geometry = []
    for atom in molecule.GetAtoms():
        point = conformer.GetAtomPosition(atom.GetIdx())
        geometry.append((atom.GetSymbol(), point.x, point.y, point.z))
    return geometry, closed_shell


def fit_sigma(
    reference_entries: Iterable[tuple[str, str, float]],
    excluded_names: frozenset[str] = frozenset({"h2o", "water"}),
) -> tuple[Optional[SigmaFit], list[str]]:
    """Fit sigma=A*V^(1/3)+B to explicitly mapped reference species."""
    from rdkit import Chem

    samples: list[tuple[float, float, frozenset[str]]] = []
    warnings: list[str] = []
    for name, smiles, sigma in reference_entries:
        if name.casefold() in excluded_names:
            warnings.append(f"reference_excluded_associating_{name}")
            continue
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            warnings.append(f"reference_smiles_invalid_{name}")
            continue
        elements = frozenset(atom.GetSymbol() for atom in molecule.GetAtoms())
        if molecule.GetNumAtoms() == 1:
            warnings.append(f"reference_excluded_single_atom_{name}")
            continue
        if not elements <= {"C", "H", "O", "N"}:
            warnings.append(f"reference_excluded_elements_{name}")
            continue
        if any(atom.GetSymbol() in {"O", "N"} and atom.GetTotalNumHs() > 0
               for atom in molecule.GetAtoms()):
            warnings.append(f"reference_excluded_associating_{name}")
            continue
        geometry, closed_shell = _rdkit_geometry(smiles)
        if not closed_shell:
            warnings.append(f"reference_excluded_not_closed_shell_{name}")
            continue
        volume, error, volume_warnings = geometry_vdw_volume(geometry)
        if volume is None or error is None or error > 0.01:
            warnings.append(f"reference_vdw_volume_unavailable_{name}")
            warnings.extend(volume_warnings)
            continue
        samples.append((volume ** (1.0 / 3.0), sigma, elements))

    if len(samples) < 3:
        warnings.append("sigma_fit_requires_at_least_3_valid_references")
        return None, warnings

    x = np.asarray([sample[0] for sample in samples], dtype=float)
    y = np.asarray([sample[1] for sample in samples], dtype=float)
    design = np.column_stack((x, np.ones_like(x)))
    slope, intercept = np.linalg.lstsq(design, y, rcond=None)[0]
    residuals = np.abs(design @ np.asarray([slope, intercept]) - y)
    loo_errors = []
    for index in range(len(samples)):
        mask = np.arange(len(samples)) != index
        loo_design = design[mask]
        if np.linalg.matrix_rank(loo_design) < 2:
            loo_errors = []
            break
        loo_coefficients = np.linalg.lstsq(loo_design, y[mask], rcond=None)[0]
        loo_errors.append(abs(float(design[index] @ loo_coefficients - y[index])))
    if not loo_errors:
        warnings.append("sigma_fit_leave_one_out_unavailable")
        loo_mae = math.nan
    else:
        loo_mae = float(np.mean(loo_errors))
    fit = SigmaFit(
        slope=float(slope),
        intercept=float(intercept),
        n=len(samples),
        mean_absolute_error=float(np.mean(residuals)),
        max_absolute_error=float(np.max(residuals)),
        leave_one_out_mae=loo_mae,
        volume_min=float(min(sample[0] for sample in samples)),
        volume_max=float(max(sample[0] for sample in samples)),
        elements=frozenset().union(*(sample[2] for sample in samples)),
    )
    return fit, warnings


def calibrated_sigma(volume: float, elements: set[str], fit: SigmaFit) -> tuple[Optional[float], list[str]]:
    warnings = []
    cube_root_volume = volume ** (1.0 / 3.0)
    if not fit.volume_min <= cube_root_volume <= fit.volume_max:
        warnings.append("target_outside_sigma_fit_size_range")
    if not elements <= fit.elements:
        warnings.append("target_outside_sigma_fit_element_range")
    if warnings:
        return None, warnings
    return fit.slope * cube_root_volume + fit.intercept, warnings


def tee_gotoh_estimates(tc_kelvin: float, pc_atm: float, omega: float) -> tuple[float, float]:
    """Return sigma (A) and epsilon/kB (K) from supplied critical properties."""
    if tc_kelvin <= 0 or pc_atm <= 0:
        raise ValueError("Tc and Pc must be positive")
    sigma = (2.3551 - 0.0874 * omega) * (tc_kelvin / pc_atm) ** (1.0 / 3.0)
    epsilon = (0.7915 + 0.1693 * omega) * tc_kelvin
    return sigma, epsilon
