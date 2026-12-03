"""Optional, isolated adapter for RMG-Py transport data."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import subprocess
from typing import Optional


GAS_CONSTANT_J_MOL_K = 8.31446261815324
JOBACK_FIX_COMMIT = "7a86f0be7847df3e3a477d0398455aae62234bc9"


def sigma_si_to_angstrom(sigma_m: float) -> float:
    return sigma_m * 1.0e10


def epsilon_si_to_kelvin(epsilon_j_mol: float) -> float:
    return epsilon_j_mol / GAS_CONSTANT_J_MOL_K


@dataclass
class RMGEstimate:
    sigma_angstrom: Optional[float]
    epsilon_kelvin: Optional[float]
    source: str
    comment: str
    raw_repr: str
    warnings: list[str]


def normalize_database_path(path: str | Path) -> tuple[Path, Path]:
    """Return (database input directory, repository root)."""
    supplied = Path(path).expanduser().resolve()
    if (supplied / "transport").is_dir():
        database_input = supplied
    elif (supplied / "input" / "transport").is_dir():
        database_input = supplied / "input"
    else:
        raise FileNotFoundError(
            f"{supplied} has neither a transport/ nor input/transport/ directory"
        )

    repository_root = database_input
    for candidate in (database_input, *database_input.parents):
        if (candidate / ".git").exists():
            repository_root = candidate
            break
    return database_input, repository_root


def check_joback_sign_fix(
    repository_root: Path,
    database_input: Optional[Path] = None,
) -> Optional[bool]:
    """Check RMG-database PR #636 ancestry or representative corrected signs."""
    try:
        result = subprocess.run(
            ["git", "-C", str(repository_root), "merge-base", "--is-ancestor",
             JOBACK_FIX_COMMIT, "HEAD"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
        if result.returncode == 0:
            return True
        if result.returncode not in (1, 128):
            return None
    except (OSError, subprocess.TimeoutExpired):
        return None

    group_roots = []
    if database_input is not None:
        group_roots.extend((
            database_input / "transport" / "groups",
            database_input / "input" / "transport" / "groups",
        ))
    group_roots.extend((
        repository_root / "input" / "transport" / "groups",
        repository_root / "transport" / "groups",
    ))
    for group_root in group_roots:
        nonring = group_root / "nonring.py"
        ring = group_root / "ring.py"
        if nonring.is_file() and ring.is_file():
            nonring_text = nonring.read_text(encoding="utf-8", errors="replace")
            ring_text = ring.read_text(encoding="utf-8", errors="replace")
            return "Pc = 0.0012" in nonring_text and "Pc = -0.0025" in ring_text
    return None


class RMGTransport:
    """Load only RMG's transport database; RMG imports stay out of other modules."""

    def __init__(self, database_path: str | Path):
        try:
            from rmgpy.data.transport import TransportDatabase
            from rmgpy.species import Species
        except ImportError as exc:
            raise RuntimeError(
                "RMG-Py is unavailable in this Python environment"
            ) from exc

        database_input, repository_root = normalize_database_path(database_path)
        self._species_class = Species
        self._database = TransportDatabase()
        self._database.load(path=os.fspath(database_input / "transport"))
        self.database_input = database_input
        self.repository_root = repository_root
        self.joback_fix_present = check_joback_sign_fix(repository_root, database_input)

    def estimate(self, smiles: str) -> RMGEstimate:
        from rmgpy import constants

        species = self._species_class().from_smiles(smiles)
        result = self._database.get_transport_properties(species)
        if not result or result[0] is None:
            return RMGEstimate(None, None, "", "", "", ["rmg_transport_unavailable"])

        data, library, _entry = result
        sigma_quantity = getattr(data, "sigma", None)
        epsilon_quantity = getattr(data, "epsilon", None)
        sigma_si = getattr(sigma_quantity, "value_si", None)
        epsilon_si = getattr(epsilon_quantity, "value_si", None)
        sigma = sigma_si_to_angstrom(sigma_si) if sigma_si is not None else None
        epsilon = epsilon_si / constants.R if epsilon_si is not None else None
        comment = str(getattr(data, "comment", "") or "")
        raw_repr = repr(data)

        if library is not None:
            source = f"RMG library: {getattr(library, 'label', str(library))}"
        elif "fixed Lennard Jones" in comment or "fallback method" in comment.lower():
            source = "RMG fixed-parameter fallback"
        else:
            source = "RMG group additivity"

        warnings = []
        if sigma == 0:
            print(f"RMG zero-sigma diagnostic for {smiles}: repr(data)={raw_repr}")
            warnings.append("rmg_sigma_zero_diagnostic_printed")
        if source == "RMG fixed-parameter fallback":
            warnings.append("rmg_fixed_parameter_fallback_used")
        if self.joback_fix_present is False:
            warnings.append("rmg_database_may_precede_joback_pr_636")
        elif self.joback_fix_present is None:
            warnings.append("rmg_joback_pr_636_status_unverified")
        return RMGEstimate(sigma, epsilon, source, comment, raw_repr, warnings)
