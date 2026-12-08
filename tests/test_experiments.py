from pathlib import Path

import pandas as pd
import pytest

import rumor_spreading_models.experiments as experiments


@pytest.fixture
def tmp_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    # experiments write to ROOT/results and ROOT/figures; keep the real ones intact
    monkeypatch.setattr(experiments, "ROOT", tmp_path)
    return tmp_path


def test_run_writes_data_figure_and_key_numbers(tmp_root: Path) -> None:
    # kurtz is the fastest experiment (~2 s); it covers the whole CLI path
    experiments.run(["kurtz"])
    assert (tmp_root / "results" / "09_kurtz.csv").exists()
    assert (tmp_root / "figures" / "09_kurtz.png").exists()
    numbers = pd.read_csv(tmp_root / "results" / "key_numbers.csv")
    assert set(numbers["experiment"]) == {"kurtz"}


def test_run_keeps_numbers_of_other_experiments(tmp_root: Path) -> None:
    results = tmp_root / "results"
    results.mkdir()
    pd.DataFrame(
        [{"experiment": "prebunk", "name": "p_star_rho1", "value": 0.5}]
    ).to_csv(results / "key_numbers.csv", index=False)
    experiments.run(["kurtz"])
    numbers = pd.read_csv(results / "key_numbers.csv")
    assert set(numbers["experiment"]) == {"kurtz", "prebunk"}


def test_run_rejects_unknown_experiment(tmp_root: Path) -> None:
    with pytest.raises(ValueError, match="unknown experiments"):
        experiments.run(["no_such_experiment"])
