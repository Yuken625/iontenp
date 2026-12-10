"""Plotting helpers for :mod:`iontenp.evolution` results."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

from iontenp.core import EvolutionResult
from iontenp.visualization._style import (
    _FIGURE_WIDTH_IN,
    _FONT_SIZE_PT,
    _LABEL_SIZE_PT,
    _MAX_FIGURE_HEIGHT_IN,
    FigureWidth,
    _place_legend_across_axes,
    _render,
    _set_decade_ticks,
)

XAxisMode = Literal["t", "tau"]
ION_FRACTION_LOG_YLIM = (1.0e-2, 2.0)


def _get_axis(result: EvolutionResult, x_axis: XAxisMode) -> np.ndarray:
    if x_axis == "t":
        return np.asarray(result.t_s, dtype=np.float64)
    if x_axis == "tau":
        return np.asarray(result.tau_cm3_s, dtype=np.float64)
    raise ValueError(f"x_axis must be 't' or 'tau', got {x_axis!r}.")


def _positive_for_log(values) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float64)
    return np.where(np.isfinite(arr) & (arr > 0.0), arr, np.nan)


def _apply_tau_axis_scale(ax, x: np.ndarray, x_axis: XAxisMode) -> None:
    if x_axis != "tau":
        return
    finite = np.asarray(x, dtype=np.float64)
    positive = finite[np.isfinite(finite) & (finite > 0.0)]
    ax.set_xscale("log")
    if positive.size == 0:
        return
    x_min = float(np.min(positive))
    x_max = float(np.max(positive))
    if x_max <= x_min:
        ax.set_xlim(x_min / 10.0, x_min * 10.0)
        return
    log_span = np.log10(x_max) - np.log10(x_min)
    pad = 10.0 ** max(0.03 * log_span, 0.03)
    ax.set_xlim(x_min / pad, x_max * pad)


_TEMPERATURE_AXES_HEIGHT_IN = 2.0
_ION_PANEL_HEIGHT_IN = 1.3
_TEMPERATURE_MARGIN_IN = 0.75
_ION_MARGIN_IN = 0.6
# Math is written with explicit font commands: mathtext.default is read when
# the text is drawn, not when it is created.
_TAU_LABEL = r"$\mathit{\tau}$ ($\mathrm{cm^{-3}\,s}$)"
_TIME_LABEL = r"$\mathit{t}$ ($\mathrm{s}$)"
_KT_LABEL = r"$\mathit{kT}$ ($\mathrm{keV}$)"
_CHARGE_LABEL = r"$\mathit{q}$"
_DENSITY_LABEL = r"$\mathit{n}_\mathrm{e}$ ($\mathrm{cm^{-3}}$)"
_ENERGY_LABEL = r"Energy density ($\mathrm{erg\,cm^{-3}}$)"
# Decades shown below the largest energy density. Losses start from zero and
# would otherwise stretch the axis over many empty decades.
_ENERGY_DECADES = 6.0
Quantity = Literal["temperature", "ion_fraction", "density", "energy"]
_QUANTITIES = ("temperature", "ion_fraction", "density", "energy")
# Cumulative electron energy losses drawn in the energy budget, keyed by the
# result.diagnostics entry, with their legend labels and line styles.
_ENERGY_LOSSES = {
    "ionization_potential_cooling_integrated_erg_cm3": (
        "ion. loss",
        {"color": "0.35", "linestyle": "--", "linewidth": 1.4},
    ),
    "radiative_cooling_integrated_erg_cm3": (
        "rad. loss",
        {"color": "0.35", "linestyle": ":", "linewidth": 1.6},
    ),
}


def _set_x_axis(ax, x: np.ndarray, x_axis: XAxisMode) -> None:
    if x_axis == "tau":
        _apply_tau_axis_scale(ax, x, x_axis)
        _set_decade_ticks(ax.xaxis)


def _draw_species_lines(
    result,
    selected,
    x,
    x_axis,
    width_in,
    values,
    ylabel,
    extra=(),
    y_decades=None,
):
    """One panel of per-species histories: electrons first, then ``selected``.

    ``values`` maps a species symbol to its history and ``extra`` adds
    ``(label, history, style)`` lines after the species. On the tau axis,
    ``y_decades`` limits the logarithmic y range to that many decades below
    the largest value drawn.
    """
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(
        figsize=(width_in, _TEMPERATURE_AXES_HEIGHT_IN + _TEMPERATURE_MARGIN_IN),
        layout="constrained",
    )
    colors = plt.get_cmap("tab10").colors
    lines = []
    for index, name in enumerate(("e", *selected)):
        if name == "e":
            style = {"color": "black", "linewidth": 1.8}
        else:
            # Beyond ten elements, repeat the colors with dashed lines.
            style = {
                "color": colors[(index - 1) % len(colors)],
                "linewidth": 1.2,
                "linestyle": "-" if index - 1 < len(colors) else "--",
            }
        lines.append((name, values[name], style))
    top = 0.0
    for label, y, style in (*lines, *extra):
        y = _positive_for_log(y) if x_axis == "tau" else np.asarray(y, dtype=np.float64)
        ax.plot(x, y, label=label, **style)
        if np.any(np.isfinite(y)):
            top = max(top, float(np.nanmax(y)))
    _set_x_axis(ax, _get_axis(result, x_axis), x_axis)
    if x_axis == "tau":
        ax.set_yscale("log")
        if y_decades is not None and top > 0.0:
            ax.set_ylim(bottom=top * 10.0**-y_decades)
            _set_decade_ticks(ax.yaxis)
    ax.set_xlabel(_TAU_LABEL if x_axis == "tau" else _TIME_LABEL)
    ax.set_ylabel(ylabel)
    _, legend = _place_legend_across_axes(fig, ax)
    # Grow the figure by the legend height so the axes height does not depend
    # on the number of elements.
    legend_in = legend.get_window_extent(fig.canvas.get_renderer()).height / fig.dpi + 0.06
    height = _TEMPERATURE_AXES_HEIGHT_IN + _TEMPERATURE_MARGIN_IN + legend_in
    fig.set_size_inches(width_in, height)
    return fig


def _draw_temperature(result, selected, x, x_axis, width_in):
    return _draw_species_lines(result, selected, x, x_axis, width_in, result.kt_keV, _KT_LABEL)


def _draw_energy(result, selected, x, x_axis, width_in):
    # Draw a loss only when it removed energy at some time; a run without that
    # loss stores zeros, which a logarithmic axis cannot show.
    extra = []
    for key, (label, style) in _ENERGY_LOSSES.items():
        loss = np.asarray(result.diagnostics.get(key, ()), dtype=np.float64)
        if loss.size and np.any(np.isfinite(loss) & (loss > 0.0)):
            extra.append((label, loss, style))
    return _draw_species_lines(
        result,
        selected,
        x,
        x_axis,
        width_in,
        result.eps_erg_cm3,
        _ENERGY_LABEL,
        extra,
        y_decades=_ENERGY_DECADES,
    )


def _draw_density(result, x, x_axis, width_in):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(
        figsize=(width_in, _TEMPERATURE_AXES_HEIGHT_IN + _TEMPERATURE_MARGIN_IN),
        layout="constrained",
    )
    # A linear y axis: n_e changes by at most the mean charge, a factor of a
    # few, which a logarithmic axis would compress into one decade.
    y = np.asarray(result.density_cm3["e"], dtype=np.float64)
    ax.plot(x, y, color="black", linewidth=1.8)
    _set_x_axis(ax, _get_axis(result, x_axis), x_axis)
    ax.set_xlabel(_TAU_LABEL if x_axis == "tau" else _TIME_LABEL)
    ax.set_ylabel(_DENSITY_LABEL)
    return fig


def _draw_ion_fractions(result, selected, x, x_axis, width_in):
    import matplotlib.pyplot as plt
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.ticker import FixedLocator

    height = _ION_PANEL_HEIGHT_IN * len(selected) + _ION_MARGIN_IN
    fig, axes = plt.subplots(
        len(selected),
        1,
        figsize=(width_in, height),
        sharex=True,
        squeeze=False,
        layout="constrained",
    )
    fig.get_layout_engine().set(h_pad=0.02, hspace=0.0)
    axes = list(axes[:, 0])
    for ax, element in zip(axes, selected, strict=True):
        fractions = np.asarray(result.ion_fractions[element], dtype=np.float64)
        stages = fractions.shape[1]
        colors = plt.get_cmap("viridis")(np.linspace(0.0, 0.92, stages))
        for q in range(stages):
            y = _positive_for_log(fractions[:, q]) if x_axis == "tau" else fractions[:, q]
            ax.plot(x, y, color=colors[q], linewidth=1.1, label=f"{element} {q}+")
        _set_x_axis(ax, _get_axis(result, x_axis), x_axis)
        if x_axis == "tau":
            ax.set_yscale("log")
            ax.set_ylim(*ION_FRACTION_LOG_YLIM)
            ax.yaxis.set_major_locator(FixedLocator([1.0e-2, 1.0e-1, 1.0]))
        ax.text(
            0.03,
            0.07,
            element,
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            bbox={
                "boxstyle": "square,pad=0.12",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.85,
            },
        )
        # One discrete color per charge stage replaces a legend, which would
        # not fit for elements with many stages.
        mappable = plt.cm.ScalarMappable(
            norm=BoundaryNorm(np.arange(-0.5, stages), stages),
            cmap=ListedColormap(colors),
        )
        colorbar = fig.colorbar(
            mappable,
            ax=ax,
            pad=0.015,
            aspect=12,
            fraction=0.05,
            ticks=np.arange(0, stages, 1 if stages <= 10 else 5),
        )
        colorbar.ax.set_title(_CHARGE_LABEL, fontsize=_FONT_SIZE_PT, pad=2)
        colorbar.ax.tick_params(which="both", length=2, pad=1.5)
        colorbar.ax.minorticks_off()
    axes[-1].set_xlabel(_TAU_LABEL if x_axis == "tau" else _TIME_LABEL)
    fig.supylabel("Ion fraction", fontsize=_LABEL_SIZE_PT)
    return fig


def plot_evolution(
    result: EvolutionResult,
    *,
    quantity: Quantity = "temperature",
    elements: Sequence[str] | None = None,
    x_axis: XAxisMode = "tau",
    width: FigureWidth = "page",
):
    """Create a publication-sized figure for one quantity.

    ``quantity`` selects the figure:

    - ``"temperature"``: ``kT`` of electrons and the selected elements in one
      panel.
    - ``"ion_fraction"``: one panel per selected element, stacked on a shared
      horizontal axis, with a discrete color bar for the charge stage ``q``.
    - ``"density"``: the electron density ``n_e`` on a linear y axis, the only
      density that changes in a one-zone run with fixed ion density.
      ``elements`` must be omitted.
    - ``"energy"``: the internal-energy density ``eps_erg_cm3`` of electrons
      and the selected elements, with the cumulative electron energy lost to
      ionization (``"ion. loss"``) and to radiation (``"rad. loss"``) from
      ``result.diagnostics``. The tau view shows six decades below the largest
      value. A loss is drawn only when it is positive at some
      time, so a run without it shows no line; a net negative loss, from
      recombination returning energy, is masked on the logarithmic axis.

    Omitted ``elements`` selects all active elements. Electrons are always
    included in the temperature and energy panels, whose legend sits above the
    axes on columns spanning the axes width: up to four in a column figure and
    up to eight at page width. The default tau view uses logarithmic axes and masks nonpositive values only for display; the numerical result is
    not modified.

    The default ``width="page"`` spans the full text width of an AAS journal
    two-column page (513.12 pt, 7.10 in), for a ``figure*`` across both
    columns; ``width="column"`` makes the figure one column (242.27 pt,
    3.35 in). The figure is included at 1:1 scale with
    ``\\includegraphics[width=\\textwidth]`` (or ``\\columnwidth``). Text is 11 pt
    and axis labels 12 pt, larger than the 10 pt body text. The height follows
    from the content; ion fractions allow at most six elements per figure. The style does not depend on the user's matplotlibrc or rcParams.

    Return a Matplotlib Figure without showing or saving it. Settings read when
    saving still apply: save without ``bbox_inches="tight"`` (it changes the
    figure width), and note that ``pdf.fonttype`` selects how fonts are
    embedded in a PDF.
    """
    if not isinstance(result, EvolutionResult):
        raise TypeError("result must be EvolutionResult.")
    if not isinstance(quantity, str) or quantity not in _QUANTITIES:
        raise ValueError(f"quantity must be one of {_QUANTITIES}; got {quantity!r}.")
    if quantity == "density" and elements is not None:
        raise ValueError("elements does not apply to quantity='density'; omit it.")
    if width not in _FIGURE_WIDTH_IN:
        raise ValueError("width must be 'column' or 'page'.")
    _get_axis(result, x_axis)
    selected = (
        tuple(result.element_symbols)
        if elements is None
        else (elements,)
        if isinstance(elements, str)
        else tuple(elements)
    )
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("elements must be nonempty and contain no duplicates.")
    unknown = [name for name in selected if name not in result.element_symbols]
    if unknown:
        raise ValueError(f"Elements are not present in result: {unknown!r}.")
    if quantity == "ion_fraction":
        height = _ION_PANEL_HEIGHT_IN * len(selected) + _ION_MARGIN_IN
        if height > _MAX_FIGURE_HEIGHT_IN:
            raise ValueError(
                f"{len(selected)} ion-fraction panels need {height:.1f} in, more than the "
                f"{_MAX_FIGURE_HEIGHT_IN} in of a page; select fewer elements per figure."
            )

    raw_x = _get_axis(result, x_axis)
    x = _positive_for_log(raw_x) if x_axis == "tau" else raw_x
    width_in = _FIGURE_WIDTH_IN[width]

    def draw():
        if quantity == "temperature":
            return _draw_temperature(result, selected, x, x_axis, width_in)
        if quantity == "energy":
            return _draw_energy(result, selected, x, x_axis, width_in)
        if quantity == "density":
            return _draw_density(result, x, x_axis, width_in)
        return _draw_ion_fractions(result, selected, x, x_axis, width_in)

    return _render(draw)


__all__ = ["plot_evolution"]
