import matplotlib

matplotlib.use("Agg")

from pathlib import Path  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from matplotlib.colors import to_hex  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from PIL import Image  # noqa: E402

from rumor_spreading_models.analysis.sensitivity import (  # noqa: E402
    final_size_by_n,
    sweep_rho,
)
from rumor_spreading_models.models.params import ModelParams  # noqa: E402
from rumor_spreading_models.simulation.monte_carlo import run_monte_carlo  # noqa: E402
from rumor_spreading_models.simulation.network import (  # noqa: E402
    simulate_network_events,
)
from rumor_spreading_models.simulation.ode import solve_ode  # noqa: E402
from rumor_spreading_models.visualization.network import (  # noqa: E402
    plot_network_final_sizes,
    plot_network_rho_sweep,
)
from rumor_spreading_models.visualization.parameter_maps import (  # noqa: E402
    plot_elasticity,
    plot_final_size_hist,
    plot_rho_sweep,
    plot_spread_by_n,
)
from rumor_spreading_models.visualization.phase_portraits import (  # noqa: E402
    plot_phase_portrait,
)
from rumor_spreading_models.visualization.spread_animation import (  # noqa: E402
    animate_spread,
)
from rumor_spreading_models.visualization.style import COLORS  # noqa: E402
from rumor_spreading_models.visualization.time_series import (  # noqa: E402
    plot_mc_vs_ode,
    plot_ode_panels,
)

MT = ModelParams("MT", beta=1.0, alpha=1.0)
ODE = solve_ode(MT, s0=0.01)
BATCH = run_monte_carlo(MT, n_people=200, k=2, n_runs=3, seed=0)
SWEEP = sweep_rho(np.linspace(0.2, 3, 20))


def _figures() -> list[Figure]:
    by_n = final_size_by_n(MT, n_people=[100, 400], n_runs=3, seed=0)
    return [
        plot_ode_panels([ODE, ODE], tau_max=20),
        plot_phase_portrait([ODE]),
        plot_rho_sweep(
            SWEEP, mc_rho=np.array([1.0]), mc_mean=np.array([0.8]), mc_std=[0.01]
        ),
        plot_elasticity(SWEEP),
        plot_mc_vs_ode(BATCH, ODE),
        plot_final_size_hist(BATCH.r_inf, limit=0.797, label="test"),
        plot_spread_by_n(by_n, reference_c=0.5),
        plot_network_final_sizes(["a", "b"], [BATCH.r_inf, BATCH.r_inf], limit=0.8),
    ]


@pytest.fixture(scope="module")
def figures() -> list[Figure]:
    figs = _figures()
    yield figs
    plt.close("all")


def test_every_plot_returns_a_figure(figures: list[Figure]) -> None:
    assert all(isinstance(fig, Figure) for fig in figures)


def test_every_axis_has_labels(figures: list[Figure]) -> None:
    for fig in figures:
        for ax in fig.axes:
            assert ax.get_xlabel(), f"missing x label in {ax.get_title()!r}"
        assert fig.axes[0].get_ylabel()


def test_ode_panels_use_fixed_group_colors() -> None:
    fig = plot_ode_panels([ODE], tau_max=20)
    colors = [to_hex(line.get_color()) for line in fig.axes[0].get_lines()]
    assert colors == [COLORS["I"], COLORS["S"], COLORS["R"]]
    plt.close(fig)


def test_ode_panels_one_axis_per_run() -> None:
    fig = plot_ode_panels([ODE, ODE, ODE], tau_max=20)
    assert len(fig.axes) == 3
    plt.close(fig)


def test_ode_panels_respect_tau_max() -> None:
    fig = plot_ode_panels([ODE], tau_max=10)
    assert max(line.get_xdata().max() for line in fig.axes[0].get_lines()) <= 10
    plt.close(fig)


def _small_spread(tmp_path: Path, **kwargs: int) -> Path:
    graph = nx.barabasi_albert_graph(40, 2, seed=1)
    run = simulate_network_events(ModelParams("MT", beta=3.0, alpha=1.0), graph, seed=1)
    layout = nx.spring_layout(graph, seed=1)
    positions = np.array([layout[v] for v in range(40)])
    path = tmp_path / "spread.gif"
    animate_spread(run, positions, np.array(graph.edges), path, **kwargs)
    return path


def test_animate_spread_writes_a_gif(tmp_path: Path) -> None:
    path = _small_spread(tmp_path, n_frames=5, fps=5)
    assert path.read_bytes()[:4] == b"GIF8"


def test_animate_spread_lasts_frames_plus_hold_at_the_given_fps(tmp_path: Path) -> None:
    path = _small_spread(tmp_path, n_frames=5, fps=5, hold=3)
    with Image.open(path) as gif:
        total_ms = 0
        for i in range(
            gif.n_frames
        ):  # identical held frames are merged into one long frame
            gif.seek(i)
            total_ms += gif.info["duration"]
    assert total_ms == 8 * 200


def test_animate_spread_rejects_a_single_frame(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="n_frames"):
        _small_spread(tmp_path, n_frames=1)


def test_network_rho_sweep_one_line_per_graph_plus_mean_field() -> None:
    rho = np.array([0.5, 1.0])
    fig = plot_network_rho_sweep(
        SWEEP.rho, SWEEP.r_inf, rho, {"ER": rho / 2, "BA": rho / 3}
    )
    ax = fig.axes[0]
    assert len(ax.get_lines()) == 3
    assert to_hex(ax.get_lines()[0].get_color()) == COLORS["R"]
    assert ax.get_xlabel() and ax.get_ylabel()
    plt.close(fig)
