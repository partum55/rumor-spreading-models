import json
import subprocess
import sys

import numpy as np
import pytest

from rumor_spreading_models.analysis.equilibria import final_size
from rumor_spreading_models.models.params import Intervention, ModelParams
from rumor_spreading_models.simulation.ode import solve_ode
from rumor_spreading_models.web import run_scenario

BASE = {
    "model": "MT",
    "rho": 3.0,
    "delta_ratio": 0.0,
    "p": 0.0,
    "n_people": 150,
    "graph_kind": "ba",
    "k": 1,
    "seed": 1,
    "t_c": None,
    "alpha_factor": 1.0,
}


def test_web_imports_without_heavy_deps() -> None:
    # Pyodide ships only numpy, scipy and networkx among our dependencies
    blocked = "('pandas', 'matplotlib', 'plotly', 'sympy')"
    code = (
        f"import sys; [sys.modules.__setitem__(m, None) for m in {blocked}]; "
        "import rumor_spreading_models.web"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_run_scenario_is_json_serializable() -> None:
    payload = run_scenario(**BASE)
    json.dumps(payload)
    assert len(payload["positions"]) == 150


def test_run_scenario_theory_matches_closed_form() -> None:
    payload = run_scenario(
        **{**BASE, "rho": 1.0, "graph_kind": "complete", "n_people": 200}
    )
    assert payload["theory"]["r_inf"] == pytest.approx(
        final_size(1.0, 0.0, 1 / 200), abs=1e-3
    )


@pytest.mark.parametrize("kind", ["ba", "ws", "er", "complete"])
def test_run_scenario_gives_3d_positions_in_unit_cube(kind: str) -> None:
    payload = run_scenario(**{**BASE, "graph_kind": kind, "n_people": 60})
    xyz = np.array(payload["positions3"])
    assert xyz.shape == (60, 3)
    assert xyz.min() >= 0
    assert xyz.max() <= 1
    assert (xyz.max(axis=0) - xyz.min(axis=0) > 0.5).all()  # uses all three axes


def test_run_scenario_same_seed_same_graph() -> None:
    first, second = run_scenario(**BASE), run_scenario(**BASE)
    assert first["edges"] == second["edges"]
    assert first["positions"] == second["positions"]


def test_run_scenario_intervention_lowers_theory_r_inf() -> None:
    cut = run_scenario(**{**BASE, "t_c": 1.5, "alpha_factor": 4.0})
    # one spreader among 150 people: s0 = 1/150, not the s0 -> 0 of relevance.md
    expected = solve_ode(
        ModelParams("MT", beta=3.0, alpha=1.0),
        s0=1 / 150,
        intervention=Intervention(t_c=1.5, beta=3.0, alpha=4.0),
    ).r_inf
    assert cut["theory"]["r_inf_ode"] == pytest.approx(expected)
    assert cut["theory"]["r_inf_ode"] < cut["theory"]["r_inf"] - 0.2


def test_run_scenario_rejects_too_many_prebunked() -> None:
    with pytest.raises(ValueError, match="p"):
        run_scenario(**{**BASE, "p": 0.999})


def test_run_scenario_rejects_unknown_graph() -> None:
    with pytest.raises(ValueError, match="graph_kind"):
        run_scenario(**{**BASE, "graph_kind": "tree"})
