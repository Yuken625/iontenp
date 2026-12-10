"""Plotting functions for :mod:`iontenp.spectral` snapshot spectra."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np

from iontenp.visualization._style import (
    _FIGURE_WIDTH_IN,
    FigureWidth,
    _place_legend_across_axes,
    _render,
)

if TYPE_CHECKING:
    from iontenp.spectral.models import SnapshotSpectrum

# iontenp.spectral is imported inside the functions: its package import loads
# the spectral backends, which plot_evolution users should not pay for.

_AXES_HEIGHT_IN = 2.2
_MARGIN_IN = 0.75
# Decades shown below the largest value in the energy range.
_DECADES = 5.0
_TOP_FACTOR = 3.0
# Nonpositive bins are drawn this factor below the bottom of the axis.
_BELOW_AXIS_FACTOR = 1.0e-3
# Plain tick labels on the logarithmic energy axis.
_ENERGY_TICKS_KEV = (0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 10.0, 20.0, 30.0, 50.0, 100.0)
_ENERGY_LABEL = r"Energy ($\mathrm{keV}$)"
_EMISSIVITY_LABEL = r"$\mathrm{photons\,cm^{-3}\,s^{-1}\,keV^{-1}}$"
_TOTAL_STYLE = {"color": "black", "linewidth": 1.3}


def _checked(spectrum) -> SnapshotSpectrum:
    from iontenp.spectral.models import SnapshotSpectrum
    from iontenp.spectral.normalization import ELEMENT_COMPONENT_UNITS

    if not isinstance(spectrum, SnapshotSpectrum):
        raise TypeError("spectrum must be SnapshotSpectrum.")
    units = spectrum.metadata.get("spectrum_units")
    if units != ELEMENT_COMPONENT_UNITS:
        raise ValueError(
            f"spectrum_units must be {ELEMENT_COMPONENT_UNITS!r} to plot photons per keV; "
            f"got {units!r}."
        )
    return spectrum


def _checked_range(energy_range_keV) -> tuple[float, float] | None:
    if energy_range_keV is None:
        return None
    values = np.asarray(energy_range_keV, dtype=np.float64)
    if values.shape != (2,) or not np.all(np.isfinite(values)) or not 0.0 < values[0] < values[1]:
        raise ValueError("energy_range_keV must be (low, high) with 0 < low < high.")
    return float(values[0]), float(values[1])


def _checked_width(width) -> float:
    if width not in _FIGURE_WIDTH_IN:
        raise ValueError("width must be 'column' or 'page'.")
    return _FIGURE_WIDTH_IN[width]


def _per_keV(spectrum: SnapshotSpectrum, values) -> np.ndarray:
    """Divide per-bin values by the bin width, independent of the grid."""
    edges = np.asarray(spectrum.energy_edges_keV, dtype=np.float64)
    return np.asarray(values, dtype=np.float64) / np.diff(edges)


def _series_style(index: int) -> dict:
    import matplotlib.pyplot as plt

    colors = plt.get_cmap("tab10").colors
    # Beyond ten series, repeat the colors with dashed lines.
    return {
        "color": colors[index % len(colors)],
        "linewidth": 1.0,
        "linestyle": "-" if index < len(colors) else "--",
    }


def _draw(series, energy_range, width_in):
    """Draw ``(label, edges, per-keV values, style)`` series as stairs on one panel."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullFormatter

    if energy_range is None:
        energy_range = (
            min(float(edges[0]) for _, edges, _, _ in series),
            max(float(edges[-1]) for _, edges, _, _ in series),
        )
    low, high = energy_range
    top = 0.0
    for _, edges, values, _ in series:
        inside = (edges[1:] > low) & (edges[:-1] < high) & np.isfinite(values) & (values > 0.0)
        if np.any(inside):
            top = max(top, float(np.max(values[inside])))
    if top <= 0.0:
        raise ValueError("The spectra have no positive value in the energy range.")
    bottom = top * 10.0**-_DECADES
    # Nonpositive bins cannot appear on a logarithmic axis. For display only,
    # draw them below the axis instead of masking them: a masked neighbour
    # drops the vertical edges of a stair, so a line confined to bins between
    # empty ones would not be drawn. Non-finite bins stay masked.
    shown = [
        np.where(
            np.isfinite(values),
            np.where(values > 0.0, values, bottom * _BELOW_AXIS_FACTOR),
            np.nan,
        )
        for _, _, values, _ in series
    ]
    fig, ax = plt.subplots(
        figsize=(width_in, _AXES_HEIGHT_IN + _MARGIN_IN),
        layout="constrained",
    )
    handles = []
    for (_, edges, _, style), values in zip(series, shown, strict=True):
        ax.stairs(values, edges, baseline=None, **style)
        handles.append(Line2D([], [], **style))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(low, high)
    ax.set_ylim(bottom, top * _TOP_FACTOR)
    ticks = [tick for tick in _ENERGY_TICKS_KEV if low <= tick <= high]
    if len(ticks) < 3:
        # A narrow range: label every 1-9 multiple of each decade.
        decades = range(int(np.floor(np.log10(low))), int(np.ceil(np.log10(high))) + 1)
        fine = [m * 10.0**k for k in decades for m in range(1, 10)]
        ticks = [float(f"{tick:.3g}") for tick in fine if low <= tick <= high]
    if len(ticks) >= 2:
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel(_ENERGY_LABEL)
    ax.set_ylabel(_EMISSIVITY_LABEL)
    _, legend = _place_legend_across_axes(
        fig,
        ax,
        handles,
        [label for label, _, _, _ in series],
    )
    # Grow the figure by the legend height so the axes height does not depend
    # on the number of entries.
    legend_in = legend.get_window_extent(fig.canvas.get_renderer()).height / fig.dpi + 0.06
    fig.set_size_inches(width_in, _AXES_HEIGHT_IN + _MARGIN_IN + legend_in)
    return fig


def plot_spectrum(
    spectrum: SnapshotSpectrum,
    *,
    energy_range_keV: tuple[float, float] | None = None,
    width: FigureWidth = "page",
):
    """Plot one snapshot spectrum split into its emission components.

    The panel shows the total and its line, continuum and pseudocontinuum
    parts, and the electron-electron bremsstrahlung (part of the continuum)
    when the spectrum includes it. Values are photons per keV: each bin is
    divided by its width, so the curves do not depend on the energy grid. Bins
    are drawn as stairs on logarithmic axes; for display only, nonpositive
    bins are drawn below the axis, so a line in isolated bins rises from it.

    ``energy_range_keV=(low, high)`` limits the energy axis; omitted, it spans
    the grid. The y axis shows five decades below the largest value in that
    range. ``width`` and the fixed style are those of
    :func:`~iontenp.visualization.plot_evolution`. Return a Matplotlib Figure
    without showing or saving it.
    """
    spectrum = _checked(spectrum)
    energy_range = _checked_range(energy_range_keV)
    width_in = _checked_width(width)
    edges = np.asarray(spectrum.energy_edges_keV, dtype=np.float64)
    components = [
        ("total", spectrum.total, _TOTAL_STYLE),
        ("line", spectrum.total_line, _series_style(0)),
        ("continuum", spectrum.total_continuum, _series_style(1)),
        ("pseudocont.", spectrum.total_pseudocontinuum, _series_style(2)),
    ]
    if spectrum.electron_electron_bremsstrahlung is not None:
        components.append(
            ("e-e brems.", spectrum.electron_electron_bremsstrahlung, _series_style(3)),
        )
    series = [
        (label, edges, _per_keV(spectrum, values), style) for label, values, style in components
    ]
    return _render(lambda: _draw(series, energy_range, width_in))


def plot_element_spectra(
    spectrum: SnapshotSpectrum,
    *,
    elements: Sequence[str] | None = None,
    energy_range_keV: tuple[float, float] | None = None,
    width: FigureWidth = "page",
):
    """Plot the total of one snapshot spectrum and the part from each element.

    Omitted ``elements`` selects every element of the spectrum. Each element
    curve is the total of its line, continuum and pseudocontinuum emission;
    electron-electron bremsstrahlung belongs to no element and is only in the
    total. The spectrum must be split by element (``spectrum.by_element``).
    Units, axes and style are those of :func:`plot_spectrum`.
    """
    spectrum = _checked(spectrum)
    if not spectrum.by_element:
        raise ValueError("spectrum is not split by element; by_element is empty.")
    available = tuple(spectrum.by_element)
    selected = (
        available
        if elements is None
        else (elements,)
        if isinstance(elements, str)
        else tuple(elements)
    )
    if not selected or len(set(selected)) != len(selected):
        raise ValueError("elements must be nonempty and contain no duplicates.")
    unknown = [name for name in selected if name not in available]
    if unknown:
        raise ValueError(f"Elements are not present in spectrum: {unknown!r}.")
    energy_range = _checked_range(energy_range_keV)
    width_in = _checked_width(width)
    edges = np.asarray(spectrum.energy_edges_keV, dtype=np.float64)
    series = [("total", edges, _per_keV(spectrum, spectrum.total), _TOTAL_STYLE)]
    series += [
        (name, edges, _per_keV(spectrum, spectrum.by_element[name].total), _series_style(i))
        for i, name in enumerate(selected)
    ]
    return _render(lambda: _draw(series, energy_range, width_in))


def _tau_label(tau_cm3_s: float) -> str:
    exponent = int(np.floor(np.log10(tau_cm3_s)))
    mantissa = tau_cm3_s / 10.0**exponent
    if np.isclose(mantissa, 1.0):
        return rf"$\mathit{{\tau}} = 10^{{{exponent}}}$"
    return rf"$\mathit{{\tau}} = {mantissa:.3g}\times10^{{{exponent}}}$"


def plot_spectra(
    spectra: Mapping[object, SnapshotSpectrum] | Sequence[SnapshotSpectrum],
    *,
    energy_range_keV: tuple[float, float] | None = None,
    width: FigureWidth = "page",
):
    """Plot the totals of several snapshot spectra, labelled by ionization age.

    ``spectra`` is the dict that
    :func:`~iontenp.spectral.synthesize_snapshot_spectra` returns or any
    sequence of spectra; only its values are used. Each legend entry is the
    ``tau`` in ``cm^-3 s`` recorded in the spectrum's ``metadata["tau_cm3_s"]``.
    The spectra may use different energy grids, since the values are photons
    per keV. Units, axes and style are those of :func:`plot_spectrum`.
    """
    from iontenp.spectral.models import SnapshotSpectrum

    if isinstance(spectra, SnapshotSpectrum):
        raise TypeError("spectra must hold several spectra; use plot_spectrum for one.")
    items = list(spectra.values()) if isinstance(spectra, Mapping) else list(spectra)
    if not items:
        raise ValueError("spectra must contain at least one spectrum.")
    labels = []
    for spectrum in items:
        _checked(spectrum)
        tau = spectrum.metadata.get("tau_cm3_s")
        if tau is None or not np.isfinite(float(tau)) or float(tau) <= 0.0:
            raise ValueError("Each spectrum must record a positive metadata['tau_cm3_s'].")
        labels.append(_tau_label(float(tau)))
    energy_range = _checked_range(energy_range_keV)
    width_in = _checked_width(width)
    series = [
        (
            label,
            np.asarray(spectrum.energy_edges_keV, dtype=np.float64),
            _per_keV(spectrum, spectrum.total),
            _series_style(i),
        )
        for i, (label, spectrum) in enumerate(zip(labels, items, strict=True))
    ]
    return _render(lambda: _draw(series, energy_range, width_in))


__all__ = ["plot_element_spectra", "plot_spectra", "plot_spectrum"]
