from pathlib import Path
import tempfile
import unittest

from transport_properties.rmg_transport import (
    check_joback_sign_fix,
    epsilon_si_to_kelvin,
    sigma_si_to_angstrom,
)


class RMGConversionTests(unittest.TestCase):
    def test_sigma_si_to_angstrom(self):
        self.assertAlmostEqual(sigma_si_to_angstrom(4.0e-10), 4.0)

    def test_molar_epsilon_si_to_kelvin(self):
        self.assertAlmostEqual(
            epsilon_si_to_kelvin(8.31446261815324 * 100.0), 100.0
        )

    def test_detects_joback_fix_in_extracted_database_snapshot(self):
        with tempfile.TemporaryDirectory() as temporary:
            database_input = Path(temporary) / "snapshot" / "input"
            groups = database_input / "transport" / "groups"
            groups.mkdir(parents=True)
            (groups / "nonring.py").write_text("Pc = 0.0012,\n", encoding="utf-8")
            (groups / "ring.py").write_text("Pc = -0.0025,\n", encoding="utf-8")
            self.assertIs(
                check_joback_sign_fix(Path(temporary), database_input), True
            )


if __name__ == "__main__":
    unittest.main()
