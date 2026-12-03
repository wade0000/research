# CHEMKIN Transport Generator

An installable Python CLI that generates CHEMKIN gas-phase transport records
from a species workbook or CSV, Gaussian `.out` logs, and optional RMG-Py
transport data. It does not launch quantum-chemistry calculations.

The package contains source code and tests only. It does not include species
workbooks, Gaussian logs, RMG databases, or generated outputs.

## Install

Python 3.11 or newer is required. RDKit is used for SMILES and geometry
operations; Conda is recommended on Windows:

```powershell
conda create -n transport-properties -c conda-forge python=3.12 numpy openpyxl rdkit pip
conda activate transport-properties
python -m pip install .
```

## Run

Provide the species workbook or CSV and the Gaussian log directory. Matching
is by exact species name or the optional explicit log-filename column; logs
are not fuzzy-matched.

```powershell
transport-properties --species "species.xlsx" --logs "logs"
```

`--output` optionally selects an exact output directory. By default, the
program creates `Outputs\TransportData_YYYYMMDD_HHMMSS` in the current
directory, adding a suffix if that name already exists:

```powershell
transport-properties --species "species.xlsx" --logs "logs" `
    --output "Outputs\TransportData_manual-run"
```

The output directory contains:

- `tran.dat`: complete CHEMKIN records only.
- `report.csv`: every input species, beginning with name, SMILES, geometry,
  epsilon/kB (K), sigma (A), dipole (D), polarizability (A^3), and Zrot (298 K).
  The next columns contain those values' sources and warnings; alternate sigma
  estimates and detailed provenance follow.

Missing values remain blank in the report and prevent that species from being
written to `tran.dat`.

## RMG-Py

RMG is optional and is imported only when `--rmg-database` is provided. The
Python environment running the CLI must be able to import `rmgpy`:

```powershell
transport-properties --species "species.csv" --logs "logs" `
    --rmg-database "path\to\RMG-database\input"
```

On Windows, RMG-Py is commonly run in Docker or WSL2. For Docker, mount this
package and the input files into the container, then set `PYTHONPATH` to the
parent of the `transport_properties` package and run:

```text
python -m transport_properties --species /workspace/species.csv \
  --logs /workspace/logs --rmg-database /workspace/RMG-database/input
```

The RMG transport adapter records the library/group source and comment,
converts sigma from meters to Angstroms, and converts epsilon from J/mol to K.
The RMG fixed-parameter fallback is explicitly identified in the report.

## Development and distribution

Run the test suite:

```powershell
python -m unittest discover -s tests -v
```

Build wheel and source distributions:

```powershell
python -m pip install build
python -m build
```

The repository includes a GitHub Actions workflow that runs the unit tests and
builds the wheel. No license has been selected; add an appropriate license
before publishing for reuse.
