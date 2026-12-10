"""Record and warning of extrapolated rates, on synthetic tables and histories."""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from iontenp.atomic_data.charge_state_rates import K_PER_KEV
from iontenp.evolution.extrapolation import (
    DEFAULT_EXTRAPOLATION_WARNING_FRACTION,
    extrapolated_rate_exposure,
    extrapolation_meta,
)

GRID_K = np.array([1e6, 1e7, 1e8, 1e9])
ION = 1e-10  # every ionization edge, cm^3 s^-1
REC = 1e-12  # every recombination column, cm^3 s^-1


def _table(entries, *, multi_edge=0.0):
    """He table with edges 0->1, 0->2, 1->2 and constant coefficients."""
    n = GRID_K.size
    return SimpleNamespace(
        te_grid_K=GRID_K,
        source_charge={"He": np.array([0, 0, 1])},
        destination_charge={"He": np.array([1, 2, 2])},
        ionization_cm3_s={"He": np.tile([ION, multi_edge, ION], (n, 1))},
        recombination_cm3_s={"He": np.full((n, 2), REC)},
        metadata={"extrapolated_rates": entries},
    )


def _result(te_K, fractions):
    return SimpleNamespace(
        t_s=np.arange(len(te_K), dtype=float),
        te_keV=np.asarray(te_K) / K_PER_KEV,
        element_symbols=("He",),
        ion_fractions={"He": np.asarray(fractions, dtype=float)},
    )


RECOMBINATION_TAIL = {
    "He": [
        {
            "process": "recombination",
            "source_charge": 2,
            "destination_charge": 1,
            "extrapolated_K": [[1e8, 1e9]],
        }
    ]
}
# He2+ -> He+ supplies f_2 * REC / (ION out of He+ + REC of He+ -> He0).
SUPPLY = REC / (ION + REC)


def test_exposure_records_range_time_fraction_and_impact():
    # Rates above 1e7 K interpolate towards the extrapolated 1e8 K value.
    result = _result(
        [5e6, 2e7, 5e8, 2e7, 5e6],
        [[1, 0, 0], [0, 0.5, 0.5], [0, 0.1, 0.9], [0, 0.6, 0.4], [1, 0, 0]],
    )
    (record,) = extrapolated_rate_exposure(
        result, _table(RECOMBINATION_TAIL), multiple_ionization=False
    )
    impact = record.pop("max_impact_estimate")
    assert record == {
        "element": "He",
        "process": "recombination",
        "source_charge": 2,
        "destination_charge": 1,
        "temperature_range_K": [1e7, None],
        "time_range_s": [1.0, 3.0],
        "max_source_fraction": 0.9,
    }
    assert impact == pytest.approx(0.9 * SUPPLY)


def test_exposure_is_empty_below_the_range_or_without_a_record():
    result = _result([5e6, 9e6], [[1, 0, 0], [0.5, 0.5, 0.0]])
    table = _table(RECOMBINATION_TAIL)
    assert extrapolated_rate_exposure(result, table, multiple_ionization=False) == []
    table.metadata = {}
    hot = _result([5e8], [[0, 0, 1]])
    assert extrapolated_rate_exposure(hot, table, multiple_ionization=False) == []


def test_multi_electron_edges_count_only_with_multiple_ionization():
    entries = {
        "He": [
            {
                "process": "ionization",
                "source_charge": 0,
                "destination_charge": 2,
                "extrapolated_K": [[1e6, 1e6]],
            }
        ]
    }
    table = _table(entries, multi_edge=1e-11)
    result = _result([1e6], [[0.7, 0.3, 0.0]])
    assert extrapolated_rate_exposure(result, table, multiple_ionization=False) == []
    (record,) = extrapolated_rate_exposure(result, table, multiple_ionization=True)
    assert record["temperature_range_K"] == [0.0, 1e7]
    assert record["max_source_fraction"] == 0.7
    # He2+ has no ionization; it is lost only by recombination to He+.
    assert record["max_impact_estimate"] == pytest.approx(0.7 * 1e-11 / REC)


def test_one_warning_only_above_the_impact_estimate_and_record_always():
    result = _result([5e8, 5e8], [[0, 0.5, 0.5], [0, 0.4, 0.6]])
    table = _table(RECOMBINATION_TAIL)
    with pytest.warns(
        UserWarning, match=r"(?s)for 1 transition,.*He 2\+ -> He 1\+ recombination.*Details: "
    ) as caught:
        meta = extrapolation_meta(
            result,
            table,
            multiple_ionization=False,
            warning_fraction=DEFAULT_EXTRAPOLATION_WARNING_FRACTION,
        )
    assert len(caught) == 1
    assert meta["warning_fraction"] == 1e-3
    assert meta["ions"][0]["max_source_fraction"] == 0.6
    assert meta["ions"][0]["max_impact_estimate"] == pytest.approx(0.6 * SUPPLY)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        quiet = extrapolation_meta(result, table, multiple_ionization=False, warning_fraction=0.01)
    assert quiet["ions"] == meta["ions"]


def test_a_dominant_ion_with_negligible_extrapolated_rate_does_not_warn():
    """The fully stripped ion dominating a hot plasma is not by itself a warning."""
    table = _table(RECOMBINATION_TAIL)
    table.recombination_cm3_s = {"He": np.full((GRID_K.size, 2), 1e-16)}
    result = _result([5e8], [[0.0, 1e-6, 1.0 - 1e-6]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        meta = extrapolation_meta(
            result,
            table,
            multiple_ionization=False,
            warning_fraction=DEFAULT_EXTRAPOLATION_WARNING_FRACTION,
        )
    assert meta["ions"][0]["max_source_fraction"] == pytest.approx(1.0, rel=1e-5)
    assert meta["ions"][0]["max_impact_estimate"] < 1e-5


def test_table_model_warns_once_with_the_worst_row():
    from iontenp.table_model.builder import _warn_extrapolated_rows

    def record(impact):
        return {
            "warning_fraction": 1e-3,
            "ions": [
                {
                    "element": "He",
                    "process": "recombination",
                    "source_charge": 2,
                    "destination_charge": 1,
                    "temperature_range_K": [1e7, None],
                    "time_range_s": [1.0, 3.0],
                    "max_source_fraction": 0.5,
                    "max_impact_estimate": impact,
                }
            ],
        }

    exposures = [
        (1000.0, 1.0, record(1e-4)),
        (2000.0, 1.0, record(5e-2)),
        (2000.0, 0.1, record(2e-2)),
    ]
    with pytest.warns(UserWarning) as caught:
        _warn_extrapolated_rows(exposures)
    assert len(caught) == 1
    text = str(caught[0].message)
    assert "this table model for 1 transition," in text
    assert "in 2 of 3 (v_shock, beta) rows, largest at v_shock=2000 km/s, beta=1" in text
    assert "result.meta['extrapolated_rates']" in text

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _warn_extrapolated_rows(exposures[:1])
