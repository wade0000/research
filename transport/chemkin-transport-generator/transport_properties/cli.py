"""Generate CHEMKIN transport data and an auditable per-species report."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass, field
from datetime import datetime
import math
import re
from pathlib import Path
from typing import Optional

from .parse_gaussian import geometry_index, parse_gaussian
from .sigma_vdw import (
    calibrated_sigma,
    fit_sigma,
    geometry_vdw_volume,
    parse_transport_dat,
    tee_gotoh_estimates,
)


@dataclass
class SpeciesInput:
    name: str
    smiles: str
    formula: str = ""
    log_name: str = ""


@dataclass
class SpeciesResult:
    name: str
    formula_input: str = ""
    formula_log: str = ""
    formula_smiles: str = ""
    smiles: str = ""
    log_file: str = ""
    log_routes: str = ""
    geometry: Optional[int] = None
    geometry_source: str = ""
    inertia_ratio: Optional[float] = None
    epsilon_rmg_K: Optional[float] = None
    epsilon_rmg_source: str = ""
    rmg_comment: str = ""
    rmg_transport_repr: str = ""
    epsilon_critical_K: Optional[float] = None
    epsilon_critical_source: str = ""
    epsilon_selected_K: Optional[float] = None
    epsilon_source: str = ""
    sigma_library_A: Optional[float] = None
    sigma_library_source: str = ""
    sigma_reference_A: Optional[float] = None
    sigma_reference_source: str = ""
    sigma_rmg_A: Optional[float] = None
    sigma_rmg_source: str = ""
    sigma_geometry_A: Optional[float] = None
    sigma_geometry_source: str = ""
    sigma_critical_A: Optional[float] = None
    sigma_critical_source: str = ""
    sigma_selected_A: Optional[float] = None
    sigma_source: str = ""
    vdw_volume_A3: Optional[float] = None
    vdw_volume_source: str = ""
    vdw_grid_relative_error: Optional[float] = None
    mu_D: Optional[float] = None
    mu_source: str = ""
    alpha_A3: Optional[float] = None
    alpha_source: str = ""
    zrot: float = 1.0
    zrot_source: str = "project assumption"
    charge: Optional[int] = None
    multiplicity: Optional[int] = None
    warning_flags: list[str] = field(default_factory=list)
    sigma_fit_slope: Optional[float] = None
    sigma_fit_intercept: Optional[float] = None
    sigma_fit_n: Optional[int] = None
    sigma_fit_mae_A: Optional[float] = None
    sigma_fit_max_abs_error_A: Optional[float] = None
    sigma_fit_loo_mae_A: Optional[float] = None
    error: str = ""


REPORT_COLUMNS: tuple[tuple[str, str], ...] = (
    ("Name", "name"),
    ("SMILES", "smiles"),
    ("Geometry index", "geometry"),
    ("Epsilon/kB (K)", "epsilon_selected_K"),
    ("Sigma (A)", "sigma_selected_A"),
    ("Dipole (D)", "mu_D"),
    ("Polarizability (A^3)", "alpha_A3"),
    ("Zrot (298 K)", "zrot"),
    ("Geometry source", "geometry_source"),
    ("Epsilon source", "epsilon_source"),
    ("Sigma source", "sigma_source"),
    ("Dipole source", "mu_source"),
    ("Polarizability source", "alpha_source"),
    ("Zrot source", "zrot_source"),
    ("Warnings", "warning_flags"),
    ("Formula from spreadsheet", "formula_input"),
    ("Formula from Gaussian log", "formula_log"),
    ("Formula from SMILES", "formula_smiles"),
    ("Gaussian log file", "log_file"),
    ("Gaussian routes", "log_routes"),
    ("Charge", "charge"),
    ("Multiplicity", "multiplicity"),
    ("Geometry inertia ratio", "inertia_ratio"),
    ("RMG epsilon estimate (K)", "epsilon_rmg_K"),
    ("RMG epsilon source", "epsilon_rmg_source"),
    ("RMG comment", "rmg_comment"),
    ("RMG raw transport record (debug)", "rmg_transport_repr"),
    ("Critical-property epsilon estimate (K)", "epsilon_critical_K"),
    ("Critical-property epsilon source", "epsilon_critical_source"),
    ("Sigma from RMG library (A)", "sigma_library_A"),
    ("Sigma from RMG library source", "sigma_library_source"),
    ("Sigma from reference file (A)", "sigma_reference_A"),
    ("Sigma from reference file source", "sigma_reference_source"),
    ("Sigma from RMG estimate (A)", "sigma_rmg_A"),
    ("Sigma from RMG estimate source", "sigma_rmg_source"),
    ("Sigma from geometry fit (A)", "sigma_geometry_A"),
    ("Sigma from geometry fit source", "sigma_geometry_source"),
    ("Critical-property sigma estimate (A)", "sigma_critical_A"),
    ("Critical-property sigma source", "sigma_critical_source"),
    ("Van der Waals volume (A^3)", "vdw_volume_A3"),
    ("Volume source", "vdw_volume_source"),
    ("Volume grid relative error", "vdw_grid_relative_error"),
    ("Sigma fit slope", "sigma_fit_slope"),
    ("Sigma fit intercept", "sigma_fit_intercept"),
    ("Sigma fit reference count", "sigma_fit_n"),
    ("Sigma fit mean absolute error (A)", "sigma_fit_mae_A"),
    ("Sigma fit maximum absolute error (A)", "sigma_fit_max_abs_error_A"),
    ("Sigma fit leave-one-out MAE (A)", "sigma_fit_loo_mae_A"),
    ("Processing error", "error"),
)
REPORT_FIELDS = [header for header, _ in REPORT_COLUMNS]


def _normalise_header(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value or "").casefold())


def load_species(path: Path) -> list[SpeciesInput]:
    """Read a CSV or workbook with molecule name and SMILES columns."""
    if path.suffix.casefold() in {".xlsx", ".xlsm"}:
        try:
            from openpyxl import load_workbook
        except ImportError as exc:
            raise RuntimeError("openpyxl is required to read Excel workbooks") from exc
        workbook = load_workbook(path, read_only=True, data_only=True)
        sheet = None
        headers = None
        for candidate in workbook.worksheets:
            candidate_headers = next(candidate.iter_rows(values_only=True), None)
            normalized = {_normalise_header(value) for value in candidate_headers or ()}
            has_name = bool(normalized & {"name", "speciesname", "moleculename"})
            has_smiles = bool(normalized & {"smiles", "canonicalsmiles"})
            if has_name and has_smiles:
                sheet = candidate
                headers = candidate_headers
                break
        if sheet is None:
            workbook.close()
            raise ValueError("no worksheet has both species name and SMILES columns")
        rows = sheet.iter_rows(values_only=True)
        next(rows, None)
        records = [dict(zip(headers, row)) for row in rows]
        workbook.close()
    else:
        with path.open(newline="", encoding="utf-8-sig") as stream:
            records = list(csv.DictReader(stream))
        headers = records[0].keys() if records else ()

    header_lookup = {_normalise_header(header): header for header in headers}
    name_key = next((header_lookup[key] for key in ("name", "speciesname", "moleculename")
                     if key in header_lookup), None)
    smiles_key = next((header_lookup[key] for key in ("smiles", "canonicalsmiles")
                       if key in header_lookup), None)
    formula_key = next((header_lookup[key] for key in ("formula", "chemicalformula")
                        if key in header_lookup), None)
    log_key = next((header_lookup[key] for key in ("log", "logfile", "gaussianlog")
                    if key in header_lookup), None)
    if name_key is None or smiles_key is None:
        raise ValueError("input must have species name and SMILES columns")

    species = []
    for row in records:
        name = str(row.get(name_key) or "").strip()
        smiles = str(row.get(smiles_key) or "").strip()
        if not name and not smiles:
            continue
        species.append(SpeciesInput(
            name=name,
            smiles=smiles,
            formula=str(row.get(formula_key) or "").strip() if formula_key else "",
            log_name=str(row.get(log_key) or "").strip() if log_key else "",
        ))
    return species


def load_critical_properties(path: Optional[Path]) -> dict[str, tuple[float, float, float]]:
    if path is None:
        return {}
    output = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            name = row.get("name") or row.get("Species Name") or ""
            if not name.strip():
                continue
            output[name.strip().casefold()] = (
                float(row["Tc_K"]),
                float(row["Pc_atm"]),
                float(row["omega"]),
            )
    return output


def _formula_counts(formula: str) -> Optional[dict[str, int]]:
    tokens = re.findall(r"([A-Z][a-z]?)(\d*)", formula)
    if not tokens or "".join(element + count for element, count in tokens) != formula:
        return None
    return {element: int(count or "1") for element, count in tokens}


def _smiles_formula(smiles: str) -> tuple[str, Optional[str]]:
    try:
        from rdkit import Chem
        from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    except ImportError:
        return "", "rdkit_unavailable_formula_not_checked"
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return "", "smiles_invalid"
    return CalcMolFormula(molecule), None


def _append_flag(result: SpeciesResult, *flags: str) -> None:
    for flag in flags:
        if flag and flag not in result.warning_flags:
            result.warning_flags.append(flag)


def _valid_positive(value: Optional[float]) -> bool:
    return value is not None and math.isfinite(value) and value > 0


def _process_species(
    item: SpeciesInput,
    log_path: Optional[Path],
    rmg,
    critical_properties: dict[str, tuple[float, float, float]],
    compute_vdw_volume: bool,
    reference_sigma_by_name: dict[str, float],
) -> SpeciesResult:
    result = SpeciesResult(
        name=item.name,
        formula_input=item.formula,
        smiles=item.smiles,
        log_file=str(log_path) if log_path else "",
    )
    reference_sigma = reference_sigma_by_name.get(item.name.casefold())
    if reference_sigma is not None:
        result.sigma_reference_A = reference_sigma
        result.sigma_reference_source = "exact name match in reference transport.dat"
    if not item.name:
        _append_flag(result, "species_name_missing")
    if not item.smiles:
        _append_flag(result, "smiles_missing")
    if item.name and (
        len(item.name) > 16 or re.search(r"\s", item.name) or not item.name.isascii()
    ):
        _append_flag(result, "invalid_chemkin_name_max_16_no_spaces")

    result.formula_smiles, smiles_warning = _smiles_formula(item.smiles) if item.smiles else (
        "", "smiles_missing"
    )
    if smiles_warning:
        _append_flag(result, smiles_warning)
    if item.formula and result.formula_smiles:
        if _formula_counts(item.formula) != _formula_counts(result.formula_smiles):
            _append_flag(result, "spreadsheet_formula_smiles_mismatch")

    if log_path is None:
        _append_flag(result, "gaussian_log_missing")
    else:
        parsed = parse_gaussian(log_path.read_text(encoding="utf-8", errors="replace"))
        result.log_routes = " | ".join(
            f"step {step.index}: {step.route}" for step in parsed.steps
        )
        result.charge = parsed.charge
        result.multiplicity = parsed.multiplicity
        _append_flag(result, *parsed.warnings)
        if parsed.geometry:
            result.formula_log = parsed.formula
            result.geometry, result.inertia_ratio, borderline = geometry_index(parsed.geometry)
            result.geometry_source = f"Gaussian step: {parsed.geometry_route}"
            if borderline:
                _append_flag(result, "geometry_index_borderline_inertia_ratio")
            if result.formula_smiles and (
                _formula_counts(parsed.formula) != _formula_counts(result.formula_smiles)
            ):
                _append_flag(result, "gaussian_formula_smiles_mismatch")
            if item.formula and (
                _formula_counts(parsed.formula) != _formula_counts(item.formula)
            ):
                _append_flag(result, "gaussian_formula_spreadsheet_mismatch")

            if compute_vdw_volume:
                volume, grid_error, volume_warnings = geometry_vdw_volume(parsed.geometry)
                result.vdw_volume_A3 = volume
                result.vdw_volume_source = f"Bondi radii / converged grid: {parsed.geometry_route}"
                result.vdw_grid_relative_error = grid_error
                _append_flag(result, *volume_warnings)
        if parsed.normal_termination:
            result.mu_D = parsed.dipole_debye
            result.mu_source = f"Gaussian step: {parsed.frequency_route}" if parsed.dipole_debye is not None else ""
            result.alpha_A3 = parsed.polarizability_angstrom3
            result.alpha_source = f"Exact polarizability, {parsed.frequency_route}" if result.alpha_A3 is not None else ""
        else:
            _append_flag(result, "gaussian_properties_rejected_incomplete_job")
        if result.charge not in (None, 0):
            _append_flag(result, "ion_dipole_origin_dependent")

    if rmg is not None and item.smiles:
        try:
            estimate = rmg.estimate(item.smiles)
            _append_flag(result, *estimate.warnings)
            result.epsilon_rmg_source = estimate.source
            result.rmg_comment = estimate.comment
            result.rmg_transport_repr = estimate.raw_repr
            result.epsilon_rmg_K = estimate.epsilon_kelvin
            if estimate.source.startswith("RMG library:"):
                result.sigma_library_A = estimate.sigma_angstrom
                result.sigma_library_source = estimate.source
            else:
                result.sigma_rmg_A = estimate.sigma_angstrom
                result.sigma_rmg_source = estimate.source
        except Exception as exc:
            _append_flag(result, "rmg_estimate_failed")
            result.error = f"RMG: {type(exc).__name__}: {exc}"
    elif item.smiles:
        _append_flag(result, "rmg_not_configured")

    properties = critical_properties.get(item.name.casefold())
    if properties:
        try:
            result.sigma_critical_A, result.epsilon_critical_K = tee_gotoh_estimates(*properties)
            result.sigma_critical_source = "Tee-Gotoh-Stewart from supplied Tc/Pc/omega"
            result.epsilon_critical_source = result.sigma_critical_source
        except ValueError as exc:
            _append_flag(result, "critical_properties_invalid")
            result.error = f"Critical properties: {exc}"
    else:
        _append_flag(result, "critical_sigma_epsilon_unavailable")

    return result


def _locate_logs(species: list[SpeciesInput], logs_dir: Path) -> dict[str, Optional[Path]]:
    files = {path.stem.casefold(): path for path in logs_dir.glob("*.out")}
    matches = {}
    for item in species:
        key = item.log_name or item.name
        matches[item.name.casefold()] = (
            logs_dir / key if item.log_name and (logs_dir / key).is_file()
            else files.get(key.casefold())
        )
    return matches


def _fit_reference_sigma(
    reference_file: Optional[Path],
    species: list[SpeciesInput],
    reference_smiles_file: Optional[Path],
):
    if reference_file is None:
        return None, ["reference_transport_dat_not_provided"]
    sigma_by_name = parse_transport_dat(str(reference_file))
    smiles_by_name = {item.name.casefold(): item.smiles for item in species if item.smiles}
    if reference_smiles_file:
        with reference_smiles_file.open(newline="", encoding="utf-8-sig") as stream:
            for row in csv.DictReader(stream):
                name = (row.get("name") or row.get("Species Name") or "").strip()
                smiles = (row.get("smiles") or row.get("SMILES") or "").strip()
                if name and smiles:
                    smiles_by_name[name.casefold()] = smiles
    references = [
        (name, smiles_by_name[name], sigma)
        for name, sigma in sigma_by_name.items()
        if name in smiles_by_name
    ]
    try:
        return fit_sigma(references)
    except ImportError as exc:
        return None, [f"sigma_fit_dependency_missing: {exc}"]
    except Exception as exc:
        return None, [f"sigma_fit_failed: {type(exc).__name__}: {exc}"]


def _select_properties(result: SpeciesResult) -> None:
    if _valid_positive(result.epsilon_rmg_K):
        result.epsilon_selected_K = result.epsilon_rmg_K
        result.epsilon_source = result.epsilon_rmg_source
    elif _valid_positive(result.epsilon_critical_K):
        result.epsilon_selected_K = result.epsilon_critical_K
        result.epsilon_source = "Tee-Gotoh-Stewart"

    library_sigma = result.sigma_library_A
    rmg_sigma = result.sigma_rmg_A
    critical_sigma = result.sigma_critical_A
    if _valid_positive(library_sigma):
        result.sigma_selected_A = library_sigma
        result.sigma_source = result.epsilon_rmg_source
    elif _valid_positive(result.sigma_reference_A):
        result.sigma_selected_A = result.sigma_reference_A
        result.sigma_source = result.sigma_reference_source
    elif _valid_positive(rmg_sigma) and 2.0 <= rmg_sigma <= 10.0:
        result.sigma_selected_A = rmg_sigma
        result.sigma_source = result.sigma_rmg_source
    elif _valid_positive(result.sigma_geometry_A):
        result.sigma_selected_A = result.sigma_geometry_A
        result.sigma_source = "calibrated Bondi-volume fit"

    candidates = [
        value for value in (
            library_sigma, result.sigma_reference_A, rmg_sigma,
            result.sigma_geometry_A, critical_sigma,
        )
        if _valid_positive(value)
    ]
    if len(candidates) > 1 and (max(candidates) - min(candidates)) / min(candidates) > 0.10:
        _append_flag(result, "sigma_sources_differ_by_more_than_10pct")
    if result.epsilon_selected_K is None:
        _append_flag(result, "epsilon_unavailable")
    if result.sigma_selected_A is None:
        _append_flag(result, "sigma_unavailable")
    if result.mu_D is None:
        _append_flag(result, "dipole_unavailable")
    if result.alpha_A3 is None:
        _append_flag(result, "polarizability_unavailable")


def _write_outputs(output_dir: Path, results: list[SpeciesResult]) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_lines = []
    names: set[str] = set()
    for result in results:
        required = (
            result.geometry, result.epsilon_selected_K, result.sigma_selected_A,
            result.mu_D, result.alpha_A3, result.zrot,
        )
        if any(value is None for value in required):
            continue
        if (not result.name or len(result.name) > 16 or re.search(r"\s", result.name)
                or not result.name.isascii()
                or result.name.casefold() in names):
            _append_flag(result, "chemkin_name_invalid_or_duplicate")
            continue
        names.add(result.name.casefold())
        output_lines.append(
            f"{result.name:<18}{result.geometry:>2d}"
            f"{result.epsilon_selected_K:>10.3f}{result.sigma_selected_A:>10.3f}"
            f"{result.mu_D:>10.3f}{result.alpha_A3:>10.3f}{result.zrot:>10.3f}"
        )
    with (output_dir / "tran.dat").open("w", encoding="ascii", newline="\n") as stream:
        stream.write("\n".join(output_lines))
        if output_lines:
            stream.write("\n")

    with (output_dir / "report.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=REPORT_FIELDS)
        writer.writeheader()
        for result in results:
            row = asdict(result)
            row["warning_flags"] = "; ".join(
                flag.replace("_", " ") for flag in result.warning_flags
            )
            writer.writerow({
                header: row.get(field_name)
                for header, field_name in REPORT_COLUMNS
            })
    return len(output_lines)


def _create_timestamped_output_dir(outputs_root: Path) -> Path:
    outputs_root.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    candidate = outputs_root / f"TransportData_{timestamp}"
    suffix = 1
    while candidate.exists():
        candidate = outputs_root / f"TransportData_{timestamp}_{suffix:02d}"
        suffix += 1
    candidate.mkdir()
    return candidate


def run(args: argparse.Namespace) -> tuple[list[SpeciesResult], object, list[str], int]:
    species = load_species(args.species)
    log_matches = _locate_logs(species, args.logs)
    critical_properties = load_critical_properties(args.critical_properties)
    fit, fit_warnings = _fit_reference_sigma(
        args.reference_transport, species, args.reference_smiles
    )
    reference_sigma_by_name = (
        parse_transport_dat(str(args.reference_transport))
        if args.reference_transport is not None else {}
    )
    rmg = None
    rmg_setup_warning = ""
    if args.rmg_database:
        try:
            from .rmg_transport import RMGTransport
            rmg = RMGTransport(args.rmg_database)
        except Exception as exc:
            rmg_setup_warning = f"RMG setup: {type(exc).__name__}: {exc}"

    results = []
    for item in species:
        try:
            result = _process_species(
                item, log_matches.get(item.name.casefold()), rmg, critical_properties,
                args.reference_transport is not None,
                reference_sigma_by_name,
            )
            _append_flag(result, *fit_warnings)
            if rmg_setup_warning:
                _append_flag(result, "rmg_setup_failed")
                result.error = rmg_setup_warning
            if fit is not None:
                result.sigma_fit_slope = fit.slope
                result.sigma_fit_intercept = fit.intercept
                result.sigma_fit_n = fit.n
                result.sigma_fit_mae_A = fit.mean_absolute_error
                result.sigma_fit_max_abs_error_A = fit.max_absolute_error
                result.sigma_fit_loo_mae_A = fit.leave_one_out_mae
            if fit is not None and result.vdw_volume_A3 is not None:
                if result.geometry == 0:
                    _append_flag(result, "single_atom_sigma_requires_reference_library")
                else:
                    elements = set(re.findall(r"[A-Z][a-z]?", result.formula_log))
                    result.sigma_geometry_A, warnings = calibrated_sigma(
                        result.vdw_volume_A3, elements, fit
                    )
                    result.sigma_geometry_source = "sigma=a*V^(1/3)+b calibrated against reference transport.dat"
                    _append_flag(result, *warnings)
            elif fit is None:
                _append_flag(result, "calibrated_geometry_sigma_unavailable")
            _select_properties(result)
        except Exception as exc:
            result = SpeciesResult(name=item.name, formula_input=item.formula, smiles=item.smiles)
            result.error = f"{type(exc).__name__}: {exc}"
            _append_flag(result, "species_processing_failed")
        results.append(result)

    return results, fit, fit_warnings, _write_outputs(args.output, results)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path,
        help="Output directory (default: Outputs/TransportData_<timestamp>)",
    )
    parser.add_argument("--rmg-database", type=Path)
    parser.add_argument("--reference-transport", type=Path)
    parser.add_argument("--reference-smiles", type=Path)
    parser.add_argument(
        "--critical-properties", type=Path,
        help="Optional CSV columns: name,Tc_K,Pc_atm,omega",
    )
    args = parser.parse_args()
    if args.output is None:
        args.output = _create_timestamped_output_dir(Path("Outputs"))

    try:
        results, fit, fit_warnings, included = run(args)
    except Exception as exc:
        parser.error(f"{type(exc).__name__}: {exc}")
    flagged = sum(bool(result.warning_flags) for result in results)
    failure_flags = {
        "species_processing_failed",
        "gaussian_log_missing",
        "smiles_invalid",
        "composite_job_not_fully_normal",
    }
    failed = sum(bool(failure_flags.intersection(result.warning_flags)) for result in results)
    print(f"Species processed: {len(results)}")
    print(f"Flagged: {flagged}; failed: {failed}; written to tran.dat: {included}")
    print(f"Output directory: {args.output.resolve()}")
    if fit is None:
        print("Sigma fit: unavailable")
    else:
        print(
            "Sigma fit: "
            f"a={fit.slope:.6f}, b={fit.intercept:.6f}, N={fit.n}, "
            f"MAE={fit.mean_absolute_error:.4f} A, "
            f"max_abs_error={fit.max_absolute_error:.4f} A, "
            f"LOO_MAE={fit.leave_one_out_mae:.4f} A"
        )
    if fit_warnings:
        print("Sigma-fit notes: " + "; ".join(fit_warnings))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
