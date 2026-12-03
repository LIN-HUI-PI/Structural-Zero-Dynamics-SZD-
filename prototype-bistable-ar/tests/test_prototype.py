import unittest

import numpy as np

from run import ar_roots, simulate


class PrototypeTests(unittest.TestCase):
    def test_transition_and_control_are_distinct(self):
        _, _, transition = simulate(40, .01, -1, .5)
        _, _, control = simulate(40, .01, -1, .3)
        self.assertGreater(transition[-1], 0)
        self.assertLess(control[-1], 0)

    def test_ar_adapter_returns_four_finite_roots(self):
        time = np.arange(400) * .01
        signal = np.sin(time) + .1 * np.cos(2 * time)
        roots, _, residuals = ar_roots(signal, 4)
        self.assertEqual(len(roots), 4)
        self.assertTrue(np.isfinite(roots).all())
        self.assertGreater(len(residuals), 0)


if __name__ == "__main__":
    unittest.main()

