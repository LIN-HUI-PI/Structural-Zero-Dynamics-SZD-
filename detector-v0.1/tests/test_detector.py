import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from szd_detector import DetectorConfig, detect


def quadratic_snapshots():
    current_gap = 0.4
    previous_gap = math.sqrt(current_gap**2 + 0.16)
    return (
        [-current_gap / 2, current_gap / 2],
        [-previous_gap / 2, previous_gap / 2],
    )


class DetectorTests(unittest.TestCase):
    def test_exact_quadratic_alerts_all_variants(self):
        current, previous = quadratic_snapshots()
        for variant in "ABCD":
            with self.subTest(variant=variant):
                result = detect(current, previous, 1e-6, DetectorConfig(variant=variant))
                self.assertEqual(result.status.value, "ALERT")
                self.assertEqual(result.pair, (0, 1))
                self.assertAlmostEqual(result.tau_estimate, 0.04, delta=1e-10)
                self.assertAlmostEqual(result.selected.rho, 1.0, delta=1e-8)

    def test_fewer_than_two_current_roots_is_uncertain(self):
        result = detect([0j], [-1 + 0j, 1 + 0j], 0.01)
        self.assertEqual(result.status.value, "UNCERTAIN")
        self.assertEqual(result.reason, "fewer_than_two_current_roots")

    def test_missing_previous_snapshot_makes_candidate_uncertain(self):
        current, _ = quadratic_snapshots()
        result = detect(current, [], 1e-6, DetectorConfig(variant="A"))
        self.assertEqual(result.status.value, "UNCERTAIN")
        self.assertEqual(result.reason, "candidate_has_unknown_snapshot_matching")

    def test_far_pair_returns_none(self):
        result = detect([-2, 2], [-2.01, 2.01], 0.001, DetectorConfig(variant="A"))
        self.assertEqual(result.status.value, "NONE")

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            detect([0, 1], [0, 1], 0)
        with self.assertRaises(ValueError):
            DetectorConfig(variant="X")
        with self.assertRaises(ValueError):
            detect([complex(float("nan"), 0), 1], [0, 1], 0.1)

    def test_cli_json_round_trip(self):
        current, previous = quadratic_snapshots()
        request = {
            "variant": "D",
            "sigma": 1e-6,
            "current_roots": [[complex(value).real, complex(value).imag] for value in current],
            "previous_roots": [[complex(value).real, complex(value).imag] for value in previous],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "window.json"
            path.write_text(json.dumps(request), encoding="utf-8")
            process = subprocess.run(
                [sys.executable, "-m", "szd_detector", str(path)],
                text=True,
                capture_output=True,
                check=False,
            )
        self.assertEqual(process.returncode, 0, process.stderr)
        output = json.loads(process.stdout)
        self.assertEqual(output["status"], "ALERT")
        self.assertEqual(output["pair"], [0, 1])


if __name__ == "__main__":
    unittest.main()

