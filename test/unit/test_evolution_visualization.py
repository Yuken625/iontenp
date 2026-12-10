from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

import iontenp
from iontenp.evolution import evolve
from iontenp.visualization import plot_evolution


def _result():
    problem = iontenp.prepare_evolution_from_shock(
        elements=("H", "He", "O"), n_ion_cm3=1.0, v_shock_km_s=1000.0, beta=0.1
    )
    return evolve(
        problem,
        t_span_s=(0.0, 1.0e4),
        t_eval_s=[0.0, 1.0, 1.0e2, 1.0e4],
    )


def test_plot_evolution_defaults_to_all_temperatures_and_preserves_result(
    isolated_evolution_atomic_data,
):
    result = _result()
    before_tau = result.tau_cm3_s.copy()
    before_fractions = {name: values.copy() for name, values in result.ion_fractions.items()}
    assert iontenp.plot_evolution is plot_evolution
    fig = plot_evolution(result)
    ax = fig.axes[0]
    assert [line.get_label() for line in ax.lines] == list(result.species_symbols)
    assert ax.get_xscale() == ax.get_yscale() == "log"
    assert np.isnan(ax.lines[0].get_xdata()[0])
    np.testing.assert_array_equal(result.tau_cm3_s, before_tau)
    for name, values in before_fractions.items():
        np.testing.assert_array_equal(result.ion_fractions[name], values)
    plt.close(fig)


@pytest.mark.parametrize("x_axis", ["t", "tau"])
def test_plot_evolution_temperature_selection_keeps_electrons(
    isolated_evolution_atomic_data,
    x_axis,
):
    result = _result()
    fig = plot_evolution(result, quantity="temperature", elements=("O",), x_axis=x_axis)
    assert len(fig.axes) == 1
    assert [line.get_label() for line in fig.axes[0].lines] == ["e", "O"]
    if x_axis == "t":
        np.testing.assert_array_equal(fig.axes[0].lines[0].get_xdata(), result.t_s)
        np.testing.assert_array_equal(fig.axes[0].lines[0].get_ydata(), result.kt_keV["e"])
    plt.close(fig)


def _panel_axes(fig):
    return [ax for ax in fig.axes if ax.get_label() != "<colorbar>"]


def _texts(fig):
    return [
        t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()
    ]


def test_plot_evolution_ion_fraction_panels_follow_elements(isolated_evolution_atomic_data):
    result = _result()
    for elements in (None, ("O", "H"), "O"):
        fig = plot_evolution(result, quantity="ion_fraction", elements=elements)
        selected = (
            result.element_symbols if elements is None else ("O",) if elements == "O" else elements
        )
        panels = _panel_axes(fig)
        assert len(panels) == len(selected)
        assert len(fig.axes) == 2 * len(selected)  # one charge-stage color bar per panel
        for ax, element in zip(panels, selected, strict=True):
            assert [t.get_text() for t in ax.texts] == [element]
            assert len(ax.lines) == result.ion_fractions[element].shape[1]
            assert ax.get_xscale() == ax.get_yscale() == "log"
            assert ax.get_ylim() == (1e-2, 2.0)
        fig.canvas.draw()
        plt.close(fig)


@pytest.mark.parametrize(
    ("width", "inches"),
    [
        ("column", 242.26653 / 72.27),
        ("page", 513.11743 / 72.27),
    ],
)
def test_plot_evolution_matches_aastex_widths_and_font_sizes(
    isolated_evolution_atomic_data,
    width,
    inches,
):
    result = _result()
    for quantity in ("temperature", "ion_fraction", "density", "energy"):
        fig = plot_evolution(result, quantity=quantity, width=width)
        assert fig.get_size_inches()[0] == pytest.approx(inches)
        texts = _texts(fig)
        # AASTeX body text is 10 pt; every label in the figure is larger.
        assert {t.get_fontsize() for t in texts} <= {11.0, 12.0}
        assert {t.get_fontname() for t in texts} == {"STIXGeneral"}
        plt.close(fig)


def test_plot_evolution_temperature_legend_spans_axes(isolated_evolution_atomic_data):
    result = _result()
    fig = plot_evolution(result, quantity="temperature")
    ax = fig.axes[0]
    legends = [a for a in ax.get_children() if isinstance(a, matplotlib.legend.Legend)]
    assert len(legends) == 4
    renderer = fig.canvas.get_renderer()
    boxes = sorted((leg.get_window_extent(renderer) for leg in legends), key=lambda b: b.x0)
    axes_box = ax.get_window_extent(renderer)
    assert boxes[0].x0 == pytest.approx(axes_box.x0, abs=0.5)
    assert boxes[-1].x1 == pytest.approx(axes_box.x1, abs=0.5)
    assert all(box.y0 >= axes_box.y1 for box in boxes)
    # Entries read row by row: e, H, He, O.
    first_row = [leg.get_texts()[0].get_text() for leg in legends]
    assert first_row == list(result.species_symbols)
    # Notebook display and bbox_inches="tight" must not crop the legend away.
    tight = fig.get_tightbbox(renderer)
    assert max(box.y1 for box in boxes) / fig.dpi <= tight.y1 + 1e-6
    plt.close(fig)


def test_plot_evolution_ignores_global_rcparams(isolated_evolution_atomic_data):
    result = _result()

    def render():
        fig = plot_evolution(result, quantity="temperature")
        fig.canvas.draw()
        image = np.asarray(fig.canvas.buffer_rgba()).copy()
        fonts = {(t.get_fontname(), t.get_fontsize()) for t in _texts(fig)}
        plt.close(fig)
        return image, fonts

    reference, reference_fonts = render()
    with plt.rc_context(
        {
            "font.size": 30,
            "font.family": "monospace",
            "font.serif": ["DejaVu Serif"],
            "mathtext.fontset": "cm",
            "lines.linewidth": 5,
            "axes.linewidth": 3,
            "xtick.direction": "out",
            "xtick.major.size": 20,
            "figure.dpi": 300,
            "axes.prop_cycle": matplotlib.cycler(color=["k"]),
        }
    ):
        image, fonts = render()
    assert fonts == reference_fonts
    np.testing.assert_array_equal(image, reference)


def test_plot_evolution_rejects_ion_figure_taller_than_page(
    isolated_evolution_atomic_data,
    monkeypatch,
):
    import iontenp.visualization.evolution as module

    result = _result()
    monkeypatch.setattr(module, "_MAX_FIGURE_HEIGHT_IN", 2.0)
    figures = plt.get_fignums()
    with pytest.raises(ValueError, match="select fewer elements"):
        plot_evolution(result, quantity="ion_fraction")
    assert plt.get_fignums() == figures


@pytest.mark.parametrize(
    "kwargs",
    [
        {"quantity": "pressure"},
        {"quantity": "density", "elements": ("O",)},
        {"quantity": ("temperature", "ion_fraction")},
        {"elements": ()},
        {"elements": ("O", "O")},
        {"elements": ("Fe",)},
        {"x_axis": "invalid"},
        {"width": "double"},
    ],
)
def test_plot_evolution_rejects_invalid_selection_before_creating_figure(
    isolated_evolution_atomic_data,
    kwargs,
):
    result = _result()
    figures = plt.get_fignums()
    with pytest.raises(ValueError):
        plot_evolution(result, **kwargs)
    assert plt.get_fignums() == figures


def test_plot_evolution_density_draws_electron_density(isolated_evolution_atomic_data):
    result = _result()
    fig = plot_evolution(result, quantity="density")
    (ax,) = fig.axes
    (line,) = ax.lines
    np.testing.assert_array_equal(line.get_ydata(), result.density_cm3["e"])
    assert ax.get_xscale() == "log"
    assert ax.get_yscale() == "linear"
    plt.close(fig)


def test_plot_evolution_energy_draws_species_and_positive_losses(isolated_evolution_atomic_data):
    import dataclasses

    result = _result()
    ion_loss = np.asarray(result.diagnostics["ionization_potential_cooling_integrated_erg_cm3"])
    radiative_loss = np.asarray(result.diagnostics["radiative_cooling_integrated_erg_cm3"])
    assert np.any(ion_loss > 0.0)
    assert not np.any(radiative_loss > 0.0)  # radiative cooling is off by default
    fig = plot_evolution(result, quantity="energy", elements=("O",))
    (ax,) = fig.axes
    assert [line.get_label() for line in ax.lines] == ["e", "O", "ion. loss"]
    for line, values in zip(
        ax.lines,
        (result.eps_erg_cm3["e"], result.eps_erg_cm3["O"], ion_loss),
        strict=True,
    ):
        values = np.asarray(values, dtype=np.float64)
        expected = np.where(values > 0.0, values, np.nan)
        np.testing.assert_array_equal(line.get_ydata(), expected)
    assert ax.get_xscale() == ax.get_yscale() == "log"
    top = max(np.nanmax(line.get_ydata()) for line in ax.lines)
    assert ax.get_ylim()[0] == pytest.approx(top * 1e-6)
    plt.close(fig)

    # A result without loss diagnostics shows the thermal energies only.
    fig = plot_evolution(dataclasses.replace(result, diagnostics={}), quantity="energy")
    assert [line.get_label() for line in fig.axes[0].lines] == list(result.species_symbols)
    plt.close(fig)


def test_plot_evolution_defaults_to_page_width(isolated_evolution_atomic_data):
    fig = plot_evolution(_result())
    assert fig.get_size_inches()[0] == pytest.approx(513.11743 / 72.27)
    plt.close(fig)


def test_plot_evolution_figure_displays_once_and_leaves_pyplot(
    isolated_evolution_atomic_data, monkeypatch
):
    pytest.importorskip("IPython")
    import IPython.display

    shown = []
    monkeypatch.setattr(IPython.display, "display", lambda obj: shown.append(obj))
    fig = plot_evolution(_result())
    assert plt.fignum_exists(fig.number)

    fig._ipython_display_()

    assert shown == [fig]
    assert not plt.fignum_exists(fig.number)
    # A later explicit display (for example ``fig`` in a new cell) still works.
    fig._ipython_display_()
    assert shown == [fig, fig]
