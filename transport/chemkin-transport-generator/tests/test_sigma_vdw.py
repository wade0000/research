import math
from pathlib import Path
import tempfile
import unittest

from transport_properties.sigma_vdw import (
    parse_transport_dat,
    sphere_union_volume,
    tee_gotoh_estimates,
)


class SphereUnionTests(unittest.TestCase):
    def test_one_sphere_matches_analytic_volume(self):
        radius = 1.7
        volume, relative_error = sphere_union_volume([((0.0, 0.0, 0.0), radius)])
        self.assertAlmostEqual(volume, 4.0 * math.pi * radius ** 3 / 3.0)
        self.assertEqual(relative_error, 0.0)

    def test_two_overlapping_spheres_match_analytic_union(self):
        radius = 1.0
        distance = 1.0
        intersection = math.pi * (4 * radius + distance) * (2 * radius - distance) ** 2 / 12
        expected = 2 * (4.0 * math.pi * radius ** 3 / 3.0) - intersection
        volume, relative_error = sphere_union_volume(
            [((0.0, 0.0, 0.0), radius), ((distance, 0.0, 0.0), radius)]
        )
        self.assertAlmostEqual(volume, expected)
        self.assertEqual(relative_error, 0.0)

    def test_tee_gotoh_estimates(self):
        sigma, epsilon = tee_gotoh_estimates(300.0, 50.0, 0.2)
        self.assertAlmostEqual(
            sigma, (2.3551 - 0.0874 * 0.2) * (300.0 / 50.0) ** (1 / 3)
        )
        self.assertAlmostEqual(epsilon, (0.7915 + 0.1693 * 0.2) * 300.0)

    def test_reads_sigma_from_transport_record(self):
        line = (
            f"{'CH4':<18}{2:>2d}{148.0:>10.3f}{3.758:>10.3f}"
            f"{0.0:>10.3f}{2.6:>10.3f}{1.0:>10.3f}"
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "transport.dat"
            path.write_text(line + "\n", encoding="ascii")
            records = parse_transport_dat(str(path))
        self.assertAlmostEqual(records["ch4"], 3.758)


if __name__ == "__main__":
    unittest.main()
