"""GIF of one rumor on a contact network, next to the shares of I, S and R."""

from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgba_array
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from PIL import Image
from scipy.spatial import cKDTree

from rumor_spreading_models.simulation.network import TELL, NetworkRun, replay
from rumor_spreading_models.simulation.ode import OdeResult
from rumor_spreading_models.visualization.style import (
    COLORS,
    MUTED,
    NAMES,
    SHARE_LABEL,
    TEXT,
    TIME_LABEL,
)

STATE_COLORS = to_rgba_array([COLORS["I"], COLORS["S"], COLORS["R"]])  # by node state
NODE_SIZES = np.array([34.0, 90.0, 34.0])  # spreaders are drawn larger
EDGE_COLOR = "#d6d6d6"
DASHED = (0, (4, 3))
FIGSIZE = (9.6, 5.4)  # 16:9, 960 x 540 px at dpi 100
DPI = 100
PALETTE_COLORS = 64  # one shared palette, no dithering: static pixels stay identical


def _states_at(run: NetworkRun, t: float) -> np.ndarray:
    """Node states after every event up to time t, shape (n_people,)."""
    n_done = int(np.searchsorted(run.events[:, 0], t, side="right"))
    return replay(run.initial_state, run.events[:n_done])


def _step_curve(
    times: np.ndarray, share: np.ndarray, t: float
) -> tuple[np.ndarray, np.ndarray]:
    """The step curve of a share up to time t, drawn with `steps-post`."""
    seen = times <= t
    return np.append(times[seen], t), np.append(share[seen], share[seen][-1])


def _shared_palette(sample: Image.Image) -> np.ndarray:
    """(n_colors, 3) palette of the sample frame, with pure white in it.

    Median cut averages the page color with the pale pixels around it, which would
    tint the whole background of the GIF; the entry nearest to white is set to white.
    """
    quantized = sample.quantize(PALETTE_COLORS, dither=Image.Dither.NONE)
    colors = np.array(quantized.getpalette(), dtype=np.uint8).reshape(-1, 3)
    colors = colors[:PALETTE_COLORS]
    colors[np.argmin(((colors.astype(int) - 255) ** 2).sum(axis=1))] = 255
    return colors


def _to_palette(image: Image.Image, colors: np.ndarray) -> Image.Image:
    """Indexed copy of the image with the exact nearest palette color per pixel.

    Pillow's own lookup is approximate (white lands on a near-white entry), so the
    matching is done here, once per distinct color.
    """
    pixels = np.asarray(image).reshape(-1, 3).astype(np.uint32)
    codes = (pixels[:, 0] << 16) | (pixels[:, 1] << 8) | pixels[:, 2]
    distinct, inverse = np.unique(codes, return_inverse=True)
    rgb = np.stack([distinct >> 16, (distinct >> 8) & 255, distinct & 255], axis=1)
    _, nearest = cKDTree(colors).query(rgb)
    indexed = Image.frombytes(
        "P", image.size, nearest[inverse].astype(np.uint8).tobytes()
    )
    indexed.putpalette(colors.flatten().tolist())
    return indexed


def _render(fig: Figure) -> Image.Image:
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB")


def animate_spread(
    run: NetworkRun,
    positions: np.ndarray,
    edges: np.ndarray,
    path: Path,
    *,
    reference: OdeResult | None = None,
    n_frames: int = 120,
    fps: int = 20,
    hold: int = 15,
) -> None:
    """Write a looping GIF of the run, from the first call to the end of the rumor.

    Left: people as dots by state, new tellings as orange lines for the moment they
    happen. Right: shares of I, S and R so far, with the mean-field curves dashed
    when `reference` is given. The last frame stays for `hold` frame lengths.
    positions is (n_people, 2), edges is (n_edges, 2).
    """
    if n_frames < 2:
        raise ValueError(f"n_frames must be at least 2, got {n_frames}")
    res = run.result
    events = run.events
    t_end = max(res.t_end, 1e-9)
    times = np.linspace(0.0, t_end, n_frames)
    shares = {
        "I": res.n_ignorants / res.n_people,
        "S": res.n_spreaders / res.n_people,
        "R": res.n_stiflers / res.n_people,
    }

    fig = Figure(figsize=FIGSIZE, dpi=DPI, facecolor="white")
    FigureCanvasAgg(fig)  # draw without pyplot, whatever backend is active
    fig.text(0.03, 0.93, "Як чутка йде мережею знайомств", fontsize=16, weight="bold")
    clock = fig.text(0.97, 0.93, "", fontsize=14, ha="right", color=TEXT)
    ax_net = fig.add_axes((0.02, 0.03, 0.58, 0.84))
    ax_net.set_axis_off()
    ax_net.set_aspect("equal")
    margin = 0.04 * np.ptp(positions, axis=0).max()
    ax_net.set_xlim(positions[:, 0].min() - margin, positions[:, 0].max() + margin)
    ax_net.set_ylim(positions[:, 1].min() - margin, positions[:, 1].max() + margin)
    ax_net.add_collection(
        LineCollection(positions[edges], colors=EDGE_COLOR, linewidths=0.7, zorder=1)
    )
    tells = LineCollection([], colors=COLORS["S"], linewidths=2.4, zorder=2)
    ax_net.add_collection(tells)
    dots = ax_net.scatter(
        positions[:, 0],
        positions[:, 1],
        s=NODE_SIZES[0],
        edgecolors="white",
        linewidths=0.6,
        zorder=3,
    )

    ax = fig.add_axes((0.67, 0.14, 0.30, 0.54))  # the legend takes the space above
    ax.set_xlim(0, t_end)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel(TIME_LABEL)
    ax.set_ylabel(SHARE_LABEL)
    ax.grid(color="#e6e6e6", linewidth=0.8)
    ax.tick_params(colors=MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    lines = {}
    for key in "ISR":
        (lines[key],) = ax.plot(
            [], [], color=COLORS[key], linewidth=2.4, drawstyle="steps-post"
        )
    handles = [
        Line2D([], [], color=COLORS[key], linewidth=2.4, label=NAMES[key])
        for key in "ISR"
    ]
    if reference is not None:
        mean_field = (reference.i_frac, reference.s_frac, reference.r_frac)
        for key, curve in zip("ISR", mean_field, strict=True):
            ax.plot(
                reference.t,
                curve,
                color=COLORS[key],
                linewidth=1.4,
                linestyle=DASHED,
                alpha=0.7,
            )
        label = "пунктир: формула (mean-field)"
        handles.append(
            Line2D([], [], color=MUTED, linewidth=1.4, linestyle=DASHED, label=label)
        )
    # above the plot, so the legend never sits on the curves
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.1, 1.02))
    for text in ax.get_legend().get_texts():
        text.set_fontsize(9.5)

    def draw(f: int) -> None:
        t = times[f]
        state = _states_at(run, t)
        dots.set_facecolors(STATE_COLORS[state])
        dots.set_sizes(NODE_SIZES[state])
        since = -1.0 if f == 0 else times[f - 1]  # tellings of this frame only
        new = (events[:, 1] == TELL) & (events[:, 0] > since) & (events[:, 0] <= t)
        tells.set_segments(positions[events[new][:, 2:4].astype(int)])
        for key, line in lines.items():
            line.set_data(*_step_curve(res.t, shares[key], t))
        heard = 1.0 - float(np.mean(state == 0))
        clock.set_text(f"дізналось {heard:.0%}   t = {t:.1f}")

    # the palette comes from the frame with the most spreaders: it has every color
    peak_t = res.t[int(np.argmax(res.n_spreaders))]
    draw(int(round(peak_t / t_end * (n_frames - 1))))
    palette = _shared_palette(_render(fig))
    frames = []
    for f in range(n_frames):
        draw(f)
        frames.append(_to_palette(_render(fig), palette))
    frame_ms = round(1000 / fps)
    durations = [frame_ms] * (n_frames - 1) + [frame_ms * (hold + 1)]
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        path, save_all=True, append_images=frames[1:], duration=durations, loop=0
    )
