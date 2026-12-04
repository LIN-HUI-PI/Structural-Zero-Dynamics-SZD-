from pathlib import Path

import pytest

from szd.cli import main


def test_test_phase_requires_frozen_calibration(tmp_path: Path):
    with pytest.raises(SystemExit, match="Run calibration first"):
        main(["run", "test", "--output", str(tmp_path)])


def test_workers_must_be_positive(tmp_path: Path):
    with pytest.raises(SystemExit, match="at least 1"):
        main(["run", "calibration", "--output", str(tmp_path), "--workers", "0"])
