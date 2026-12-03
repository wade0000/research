import unittest

from transport_properties.parse_gaussian import (
    geometry_index,
    parse_gaussian,
    split_gaussian_steps,
)


CH4_LOG_EXCERPT = """\
 # opt=tight freq=hinderedrotor g4
 Charge =  0 Multiplicity = 1
 Standard orientation:
 ---------------------------------------------------------------------
 Center     Atomic      Atomic             Coordinates (Angstroms)
 Number     Number       Type             X           Y           Z
 ---------------------------------------------------------------------
      1          6           0        0.000000    0.000000    0.000000
      2          1           0        0.630382    0.630382    0.630382
      3          1           0       -0.630382   -0.630382    0.630382
      4          1           0       -0.630382    0.630382   -0.630382
      5          1           0        0.630382   -0.630382   -0.630382
 ---------------------------------------------------------------------
 Normal termination of Gaussian 16 at Mon Mar 30 15:22:08 2026.
 Link1: Proceeding to internal job step number 2
 #N Geom=AllCheck Guess=TCheck SCRF=Check B3LYP/GTBas3 Freq
 Charge =  0 Multiplicity = 1
 Isotropic polarizability for W=    0.000000       13.21 Bohr**3.
 Dipole moment (field-independent basis, Debye):
    X= 0.0000 Y= 0.0000 Z= 0.0000 Tot= 0.0000
 Exact polarizability:  13.208   0.000  13.208   0.000   0.000  13.208
 Frequencies --   1341.2646  1341.2646  1341.2646
 Normal termination of Gaussian 16 at Mon Mar 30 15:22:13 2026.
"""


class GaussianParserTests(unittest.TestCase):
    def test_selects_frequency_properties_from_frequency_step(self):
        parsed = parse_gaussian(CH4_LOG_EXCERPT)
        self.assertEqual(len(parsed.steps), 2)
        self.assertIn("g4", parsed.geometry_route.lower())
        self.assertIn("b3lyp/gtbas3", parsed.frequency_route.lower())
        self.assertEqual(parsed.formula, "CH4")
        self.assertEqual(parsed.dipole_debye, 0.0)
        self.assertAlmostEqual(parsed.polarizability_angstrom3, 13.208 * 0.148185)
        self.assertTrue(parsed.normal_termination)

    def test_parses_fused_signed_polarizability_fields(self):
        excerpt = CH4_LOG_EXCERPT.replace(
            "13.208   0.000  13.208   0.000   0.000  13.208",
            "13.208-0.00013.208-0.000-0.00013.208",
        )
        parsed = parse_gaussian(excerpt)
        self.assertEqual(
            parsed.polarizability_au,
            [13.208, -0.0, 13.208, -0.0, -0.0, 13.208],
        )

    def test_incomplete_step_is_rejected(self):
        excerpt = CH4_LOG_EXCERPT.replace(
            "Normal termination of Gaussian 16 at Mon Mar 30 15:22:13 2026.",
            "Error termination",
        )
        parsed = parse_gaussian(excerpt)
        self.assertFalse(parsed.normal_termination)
        self.assertIn("composite_job_not_fully_normal", parsed.warnings)

    def test_splitter_records_all_job_steps(self):
        steps = split_gaussian_steps(CH4_LOG_EXCERPT)
        self.assertEqual([step.index for step in steps], [1, 2])
        self.assertTrue(all(step.route for step in steps))

    def test_geometry_index_for_atoms_linear_and_nonlinear_species(self):
        examples = {
            "Ar": ([("Ar", 0.0, 0.0, 0.0)], 0),
            "CO2": ([("O", 0.0, 0.0, -1.16), ("C", 0.0, 0.0, 0.0),
                     ("O", 0.0, 0.0, 1.16)], 1),
            "C2H2": ([("C", 0.0, 0.0, -0.6), ("H", 0.0, 0.0, -1.66),
                      ("C", 0.0, 0.0, 0.6), ("H", 0.0, 0.0, 1.66)], 1),
            "H2O": ([("O", 0.0, 0.0, 0.0), ("H", 0.76, 0.0, 0.59),
                     ("H", -0.76, 0.0, 0.59)], 2),
            "CH4": ([("C", 0.0, 0.0, 0.0), ("H", 0.63, 0.63, 0.63),
                     ("H", -0.63, -0.63, 0.63), ("H", -0.63, 0.63, -0.63),
                     ("H", 0.63, -0.63, -0.63)], 2),
        }
        for name, (geometry, expected) in examples.items():
            with self.subTest(name=name):
                result, _ratio, _borderline = geometry_index(geometry)
                self.assertEqual(result, expected)


if __name__ == "__main__":
    unittest.main()
