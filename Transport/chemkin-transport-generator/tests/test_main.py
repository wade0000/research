import csv
from pathlib import Path
import tempfile
import unittest

from transport_properties.cli import (
    SpeciesResult,
    _create_timestamped_output_dir,
    _select_properties,
    _write_outputs,
    load_species,
)


class PackageCliTests(unittest.TestCase):
    def test_loads_species_csv(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "species.csv"
            path.write_text(
                "species name,SMILES,formula\nMethane,C,CH4\n",
                encoding="utf-8",
            )
            species = load_species(path)
        self.assertEqual(len(species), 1)
        self.assertEqual((species[0].name, species[0].smiles, species[0].formula),
                         ("Methane", "C", "CH4"))

    def test_selects_fallback_with_explicit_provenance(self):
        source = "RMG fixed-parameter fallback"
        result = SpeciesResult(
            name="Methane",
            epsilon_rmg_K=148.6,
            epsilon_rmg_source=source,
            sigma_rmg_A=3.758,
            sigma_rmg_source=source,
        )
        _select_properties(result)
        self.assertEqual(result.epsilon_source, source)
        self.assertEqual(result.sigma_source, source)

    def test_report_starts_with_requested_fields_then_sources(self):
        result = SpeciesResult(
            name="Methane", smiles="C", geometry=2,
            epsilon_selected_K=141.4, epsilon_source="RMG library: GRI-Mech",
            sigma_selected_A=3.746, sigma_source="RMG library: GRI-Mech",
            mu_D=0.0, alpha_A3=2.59, zrot=13.0,
            warning_flags=["gaussian_log_missing"],
        )
        with tempfile.TemporaryDirectory() as temporary:
            _write_outputs(Path(temporary), [result])
            with (Path(temporary) / "report.csv").open(
                newline="", encoding="utf-8-sig"
            ) as stream:
                reader = csv.DictReader(stream)
                row = next(reader)
                headers = reader.fieldnames
        self.assertEqual(headers[:14], [
            "Name", "SMILES", "Geometry index", "Epsilon/kB (K)", "Sigma (A)",
            "Dipole (D)", "Polarizability (A^3)", "Zrot (298 K)",
            "Geometry source", "Epsilon source", "Sigma source", "Dipole source",
            "Polarizability source", "Zrot source",
        ])
        self.assertEqual(row["Warnings"], "gaussian log missing")
        self.assertIn("Sigma from geometry fit (A)", headers)

    def test_transport_record_has_chemkin_width(self):
        result = SpeciesResult(
            name="Methane", geometry=2, epsilon_selected_K=141.4,
            sigma_selected_A=3.746, mu_D=0.0, alpha_A3=2.59, zrot=13.0,
        )
        with tempfile.TemporaryDirectory() as temporary:
            written = _write_outputs(Path(temporary), [result])
            line = (Path(temporary) / "tran.dat").read_text(
                encoding="ascii"
            ).strip()
        self.assertEqual(written, 1)
        self.assertEqual(len(line), 70)

    def test_timestamped_output_directories_do_not_overwrite(self):
        with tempfile.TemporaryDirectory() as temporary:
            first = _create_timestamped_output_dir(Path(temporary))
            second = _create_timestamped_output_dir(Path(temporary))
        self.assertNotEqual(first.name, second.name)
        self.assertTrue(first.name.startswith("TransportData_"))


if __name__ == "__main__":
    unittest.main()
