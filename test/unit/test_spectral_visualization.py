from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

import iontenp
from iontenp.core import PlasmaComposition, get_element
from iontenp.spectral import ElementSpectrum, SnapshotSpectrum
from iontenp.spectral.normalization import VOLUME_EMISSIVITY_METADATA
from iontenp.visualization import plot_element_spectra, plot_spectra, plot_spectrum


def _spectrum(
    tau_cm3_s: float = 1.0e11,
    *,
    edges=None,
    eebrems: bool = False,
    metadata: dict | None = None,
) -> SnapshotSpectrum:
    edges = np.geomspace(0.3, 8.0, 41) if edges is None else np.asarray(edges, dtype=float)
    centers = np.sqrt(edges[:-1] * edges[1:])
    width = np.diff(edges)
    composition = PlasmaComposition(
        elements=(get_element("H"), get_element("O")),
        ion_densities_cm3=np.asarray([1.0, 1.0e-3]),
    )
    line = np.where(np.abs(centers - 0.65) < 0.03, 1.0e-12, 0.0)
    by_element = {
        "H": ElementSpectrum(
            element=get_element("H"),
            energy_edges_keV=edges,
            continuum=1.0e-14 * np.exp(-centers) * width,
            line=np.zeros_like(centers),
            pseudocontinuum=np.zeros_like(centers),
        ),
        "O": ElementSpectrum(
            element=get_element("O"),
            energy_edges_keV=edges,
            continuum=1.0e-15 * np.exp(-centers) * width,
            line=line * width,
            pseudocontinuum=1.0e-16 * width,
        ),
    }
    record = {**VOLUME_EMISSIVITY_METADATA, "tau_cm3_s": tau_cm3_s}
    record.update(metadata or {})
    spectrum = SnapshotSpectrum(
        composition=composition,
        energy_edges_keV=edges,
        by_element=by_element,
        electron_electron_bremsstrahlung=(1.0e-16 * np.exp(-centers) * width if eebrems else None),
        metadata=record,
    )
    spectrum.validate()
    return spectrum


def _legend_labels(fig) -> list[str]:
    """Legend entries in reading order (row by row across the columns)."""
    (ax,) = fig.axes
    legends = [a for a in ax.get_children() if isinstance(a, matplotlib.legend.Legend)]
    renderer = fig.canvas.get_renderer()
    legends.sort(key=lambda legend: legend.get_window_extent(renderer).x0)
    columns = [[t.get_text() for t in legend.get_texts()] for legend in legends]
    rows = max(len(column) for column in columns)
    return [
        column[row]
        for row in range(rows)
        for column in columns
        if row < len(column) and column[row]
    ]


def _stairs(fig):
    return [
        patch for patch in fig.axes[0].patches if isinstance(patch, matplotlib.patches.StepPatch)
    ]


def _per_keV(spectrum, values):
    """Per-keV values with nonpositive bins masked, as the axis range sees them."""
    values = np.asarray(values, dtype=float) / np.diff(spectrum.energy_edges_keV)
    return np.where(values > 0.0, values, np.nan)


def _drawn(values, bottom):
    """Per-keV values as drawn: nonpositive bins below the axis bottom."""
    return np.where(np.isnan(values), bottom * 1.0e-3, values)


def test_plot_spectrum_draws_components_per_keV():
    spectrum = _spectrum()
    fig = plot_spectrum(spectrum)
    assert _legend_labels(fig) == ["total", "line", "continuum", "pseudocont."]
    expected = (
        spectrum.total,
        spectrum.total_line,
        spectrum.total_continuum,
        spectrum.total_pseudocontinuum,
    )
    stairs = _stairs(fig)
    assert len(stairs) == len(expected)
    top = np.nanmax(_per_keV(spectrum, spectrum.total))
    for patch, values in zip(stairs, expected, strict=True):
        data = patch.get_data()
        np.testing.assert_array_equal(data.edges, spectrum.energy_edges_keV)
        np.testing.assert_allclose(
            data.values,
            _drawn(_per_keV(spectrum, values), top * 1e-5),
            rtol=1e-15,
        )
    ax = fig.axes[0]
    assert ax.get_xscale() == ax.get_yscale() == "log"
    assert ax.get_xlim() == pytest.approx((0.3, 8.0))
    assert ax.get_ylim() == pytest.approx((top * 1e-5, top * 3.0))
    plt.close(fig)


def test_line_in_one_isolated_bin_rises_from_below_the_axis():
    # A line confined to one bin between empty bins: masking the empty bins
    # would drop the stair's vertical edges and leave the line undrawn.
    spectrum = _spectrum()
    fig = plot_spectrum(spectrum)
    ax = fig.axes[0]
    line = _stairs(fig)[1].get_data().values
    bottom = ax.get_ylim()[0]
    assert np.all(np.isfinite(line))
    empty = spectrum.total_line <= 0.0
    assert np.any(empty)
    assert np.all(line[empty] < bottom)
    assert np.all(line[~empty] > bottom)
    plt.close(fig)


def test_plot_spectrum_adds_electron_electron_bremsstrahlung_when_present():
    fig = plot_spectrum(_spectrum(eebrems=True))
    assert _legend_labels(fig)[-1] == "e-e brems."
    assert len(_stairs(fig)) == 5
    plt.close(fig)


def test_energy_range_sets_axis_and_y_reference():
    spectrum = _spectrum()
    fig = plot_spectrum(spectrum, energy_range_keV=(1.0, 3.0))
    ax = fig.axes[0]
    assert ax.get_xlim() == pytest.approx((1.0, 3.0))
    edges = spectrum.energy_edges_keV
    inside = (edges[1:] > 1.0) & (edges[:-1] < 3.0)
    top = np.nanmax(_per_keV(spectrum, spectrum.total)[inside])
    assert ax.get_ylim()[1] == pytest.approx(top * 3.0)
    plt.close(fig)


def test_plot_element_spectra_follows_elements():
    spectrum = _spectrum()
    for elements, selected in ((None, ["H", "O"]), (("O",), ["O"]), ("H", ["H"])):
        fig = plot_element_spectra(spectrum, elements=elements)
        assert _legend_labels(fig) == ["total", *selected]
        for patch, name in zip(_stairs(fig)[1:], selected, strict=True):
            top = np.nanmax(_per_keV(spectrum, spectrum.total))
            np.testing.assert_allclose(
                patch.get_data().values,
                _drawn(_per_keV(spectrum, spectrum.by_element[name].total), top * 1e-5),
            )
        plt.close(fig)


def test_plot_spectra_labels_tau_and_accepts_mapping_or_sequence():
    young = _spectrum(1.0e10)
    old = _spectrum(3.0e11, edges=np.geomspace(0.3, 8.0, 81))
    for spectra in ({1.0e10: young, 3.0e11: old}, [young, old]):
        fig = plot_spectra(spectra)
        assert _legend_labels(fig) == [
            r"$\mathit{\tau} = 10^{10}$",
            r"$\mathit{\tau} = 3\times10^{11}$",
        ]
        stairs = _stairs(fig)
        assert stairs[1].get_data().edges.size == 81
        plt.close(fig)


@pytest.mark.parametrize("width", ["column", "page"])
def test_spectrum_figures_use_fixed_widths_and_fonts(width):
    inches = {"column": 242.26653 / 72.27, "page": 513.11743 / 72.27}[width]
    spectrum = _spectrum()
    for fig in (
        plot_spectrum(spectrum, width=width),
        plot_element_spectra(spectrum, width=width),
        plot_spectra([spectrum], width=width),
    ):
        assert fig.get_size_inches()[0] == pytest.approx(inches)
        texts = [
            t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()
        ]
        assert {t.get_fontsize() for t in texts} <= {11.0, 12.0}
        assert {t.get_fontname() for t in texts} == {"STIXGeneral"}
        plt.close(fig)


def test_plot_spectrum_ignores_global_rcparams():
    spectrum = _spectrum()

    def render():
        fig = plot_spectrum(spectrum)
        image = np.asarray(fig.canvas.buffer_rgba()).copy()
        plt.close(fig)
        return image

    reference = render()
    with plt.rc_context(
        {
            "font.size": 30,
            "font.family": "monospace",
            "lines.linewidth": 5,
            "figure.dpi": 300,
            "axes.prop_cycle": matplotlib.cycler(color=["k"]),
        }
    ):
        image = render()
    np.testing.assert_array_equal(image, reference)


def test_top_level_exports():
    assert iontenp.plot_spectrum is plot_spectrum
    assert iontenp.plot_element_spectra is plot_element_spectra
    assert iontenp.plot_spectra is plot_spectra


@pytest.mark.parametrize(
    ("call", "error"),
    [
        (lambda s: plot_spectrum(s, energy_range_keV=(3.0, 1.0)), ValueError),
        (lambda s: plot_spectrum(s, energy_range_keV=(0.0, 1.0)), ValueError),
        (lambda s: plot_spectrum(s, width="double"), ValueError),
        (lambda s: plot_spectrum(s, energy_range_keV=(20.0, 30.0)), ValueError),
        (lambda s: plot_spectrum([s]), TypeError),
        (lambda s: plot_element_spectra(s, elements=()), ValueError),
        (lambda s: plot_element_spectra(s, elements=("O", "O")), ValueError),
        (lambda s: plot_element_spectra(s, elements=("Fe",)), ValueError),
        (lambda s: plot_spectra(s), TypeError),
        (lambda s: plot_spectra([]), ValueError),
    ],
)
def test_invalid_input_is_rejected_without_leaving_figures(call, error):
    spectrum = _spectrum()
    figures = plt.get_fignums()
    with pytest.raises(error):
        call(spectrum)
    assert plt.get_fignums() == figures


def test_spectra_without_photon_units_tau_or_elements_are_rejected():
    with pytest.raises(ValueError, match="spectrum_units"):
        plot_spectrum(_spectrum(metadata={"spectrum_units": "erg cm^-3 s^-1 bin^-1"}))
    with pytest.raises(ValueError, match="tau_cm3_s"):
        plot_spectra([_spectrum(metadata={"tau_cm3_s": None})])
    base = _spectrum()
    direct = SnapshotSpectrum(
        composition=base.composition,
        energy_edges_keV=base.energy_edges_keV,
        by_element={},
        direct_components={
            "continuum": base.total_continuum,
            "line": base.total_line,
            "pseudocontinuum": base.total_pseudocontinuum,
        },
        metadata=base.metadata,
    )
    with pytest.raises(ValueError, match="by_element"):
        plot_element_spectra(direct)
    plt.close("all")


def test_render_keeps_interactive_mode_turned_on_by_the_backend():
    # The notebook inline backend turns interactive mode on when the first
    # figure loads it; leaving the style context must not turn it off again,
    # or later figures are not displayed at the end of their cells.
    from iontenp.visualization._style import _render

    was = matplotlib.is_interactive()
    try:
        matplotlib.interactive(False)

        def draw():
            matplotlib.interactive(True)
            return plt.figure()

        plt.close(_render(draw))
        assert matplotlib.is_interactive()
        plt.close(_render(plt.figure))
        assert matplotlib.is_interactive()
    finally:
        matplotlib.interactive(was)


def test_spectrum_figures_default_to_page_width():
    spectrum = _spectrum()
    for fig in (plot_spectrum(spectrum), plot_element_spectra(spectrum), plot_spectra([spectrum])):
        assert fig.get_size_inches()[0] == pytest.approx(513.11743 / 72.27)
        plt.close(fig)


def _legend_count(fig) -> int:
    (ax,) = fig.axes
    return sum(isinstance(a, matplotlib.legend.Legend) for a in ax.get_children())


def test_legend_columns_grow_with_figure_width():
    edges = np.geomspace(0.3, 8.0, 41)
    spectra = [_spectrum(tau, edges=edges) for tau in (1e8, 1e9, 1e10, 1e11, 1e12, 1e13)]
    # Six entries: one row at page width; a column figure allows at most four
    # columns, and fewer when four of these labels would not fit.
    fig = plot_spectra(spectra, width="page")
    assert _legend_count(fig) == 6
    plt.close(fig)
    fig = plot_spectra(spectra, width="column")
    assert 2 <= _legend_count(fig) <= 4
    plt.close(fig)
    # Fewer entries than four still span the axes on four columns.
    fig = plot_spectra(spectra[:2], width="page")
    assert _legend_count(fig) == 4
    plt.close(fig)
