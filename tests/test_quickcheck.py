import json

import numpy as np

from szd.cli import FROZEN, main, quickcheck
from szd.reference import ALPHA, Flow, generate


def test_frozen_parameters_are_v01_values():
    assert FROZEN == {
        "g_min": 2,
        "band": [0.5, 1.5],
        "eta_max": 0.2,
        "seeds": {"calibration": 721049, "test": 3862407, "bootstrap": 930851},
    }


def test_exact_quadratic_square_root_law():
    flow = Flow(np.array([-0.5, 0.5]), ALPHA)
    collision = 0.25
    for offset in (0.1, 0.04, 0.01, 0.0025):
        roots = flow.roots(collision - offset)
        assert np.isclose(abs(roots[0] - roots[1]), np.sqrt(8 * ALPHA * offset))


def test_generators_are_deterministic_for_fixed_rng():
    first = generate("B", 6, np.random.default_rng(1234))
    second = generate("B", 6, np.random.default_rng(1234))
    assert np.array_equal(first[0], second[0])
    assert first[1] == second[1]


def test_quickcheck_runs(capsys):
    quickcheck()
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "ok"


def test_info_command(capsys):
    assert main(["info"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["g_min"] == 2
