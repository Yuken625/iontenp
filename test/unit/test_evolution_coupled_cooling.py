"""Independent edge budgets and coupled energy/charge derivatives (CGS)."""

from dataclasses import replace

import numpy as np
import pytest

from iontenp.atomic_data.charge_state_rates import K_PER_KEV
from iontenp.atomic_data.charge_transitions import ChargeTransitionRateTable
from iontenp.atomic_data.cooling_rates import CoolingRateTable
from iontenp.atomic_data.ionization_potential import IonizationPotentialTable
from iontenp.core.constants import ERG_PER_KEV, get_element
from iontenp.core.plasma import PlasmaComposition
from iontenp.evolution.api import _evolve
from iontenp.evolution.atomic_data import EvolutionAtomicData
from iontenp.evolution.charge_state_rates import ChargeStateRateProvider
from iontenp.evolution.cooling import (
    CompositeElectronCoolingModel,
    IonizationPotentialCoolingModel,
)
from iontenp.evolution.ionization import element_ionization_rhs
from iontenp.evolution.jacobian import CoupledEvolutionJacobian
from iontenp.evolution.radiative_cooling import RadiativeCoolingModel
from iontenp.evolution.rhs import EvolutionRHSKernel
from iontenp.evolution.state import runtime_plasma_state_from_ion_fractions
from iontenp.evolution.state_vector import build_state_vector_layout, pack_state_vector


@pytest.mark.parametrize("with_release", [True, False])
@pytest.mark.parametrize("edge,expected_ev", [("ion", -13.6), ("rr", 13.6), ("double", -79.0)])
def test_single_event_potential_release(edge, expected_ev, with_release):
    symbol = "He" if edge == "double" else "H"
    ip = np.array([24.6, 54.4] if edge == "double" else [13.6]) * ERG_PER_KEV / 1000
    composition = PlasmaComposition(
        elements=(get_element(symbol),), ion_densities_cm3=np.array([2.0])
    )
    f = np.array([0.3, 0.4, 0.3] if edge == "double" else [0.3, 0.7])
    ion = np.zeros((len(f), len(f)))
    rec = np.zeros(len(ip))
    source = 1 if edge == "rr" else 0
    if edge == "rr":
        rec[0] = 3e-10
    else:
        ion[-1, 0] = 3e-10
    plasma = runtime_plasma_state_from_ion_fractions(
        composition, np.array([1e-9, 1e-9]), {symbol: f}
    )
    df = element_ionization_rhs(f, plasma.electron_density_cm3, ion, rec)
    df_ionization = element_ionization_rhs(f, plasma.electron_density_cm3, ion, np.zeros_like(rec))
    model = IonizationPotentialCoolingModel()
    prepared = model.prepare(
        composition,
        IonizationPotentialTable({symbol: ip}),
        include_recombination_release=with_release,
    )

    class NoRates:
        def interpolate(self, *_):
            raise AssertionError("The thermal source must reuse the existing df/dt.")

    release = model.energy_source_rhs(
        0.0,
        plasma,
        NoRates(),
        prepared=prepared,
        ion_fraction_rhs={symbol: df},
        ionization_fraction_rhs={symbol: df_ionization},
    )[0]
    events_cm3_s = plasma.electron_density_cm3 * 2.0 * f[source] * 3e-10
    if not with_release:
        # Without a photon table recombination energy leaves as radiation.
        expected_ev = 0.0 if edge == "rr" else expected_ev
        assert release == pytest.approx(
            events_cm3_s * expected_ev * ERG_PER_KEV / 1000, rel=1e-14, abs=0.0
        )
        assert release <= 0.0
        return
    assert release == pytest.approx(events_cm3_s * expected_ev * ERG_PER_KEV / 1000, rel=1e-14)
    assert df.sum() == pytest.approx(0.0, abs=1e-25)
    assert release + 2.0 * np.dot(np.r_[0.0, np.cumsum(ip)], df) == 0.0
    if edge == "rr":
        # H+ captures a 5 eV electron: photon 18.6 eV, release 13.6 eV.
        photon_loss = events_cm3_s * 18.6 * ERG_PER_KEV / 1000
        assert release - photon_loss == pytest.approx(-events_cm3_s * 5 * ERG_PER_KEV / 1000)


def coupled_fixture(multiple_ionization=True):
    table = ChargeTransitionRateTable(
        te_grid_K=np.array([0.5, 2.0, 4.0]) * K_PER_KEV,
        source_charge={"He": [0, 0, 1]},
        destination_charge={"He": [1, 2, 2]},
        ionization_cm3_s={"He": np.array([[1, 3, 2], [2, 6, 4], [4, 9, 8]]) * 1e-10},
        recombination_cm3_s={"He": np.array([[4, 5], [2, 3], [1, 2]]) * 1e-10},
        metadata={"database": {"family": "atomdb", "release": "3.1.3"}},
    )
    ip = IonizationPotentialTable(
        {"He": np.array([24.6, 54.4]) * ERG_PER_KEV / 1000}, atomdb_version="3.1.3"
    )
    photons = CoolingRateTable(
        te_grid_keV=np.array([0.5, 2.0, 4.0]),
        energy_edges_keV=np.array([1e-5, 100.0]),
        components={"total": {"He": np.array([[1, 2, 5], [3, 6, 7], [4, 5, 9]]) * 1e-22}},
        metadata={"atomdb_version": "3.1.3", "energy_band_kind": "bolometric_equivalent"},
    )
    composition = PlasmaComposition(
        elements=(get_element("He"),), ion_densities_cm3=np.array([2.0])
    )
    f = {"He": np.array([0.2, 0.3, 0.5])}
    ne = 2 * (0.3 + 2 * 0.5)
    y = pack_state_vector(
        np.array([1.5 * ne * 1.3, 1.5 * 2 * 2.2]) * ERG_PER_KEV,
        f,
        build_state_vector_layout(composition, include_ion_fractions=True),
    )
    kwargs = dict(
        composition=composition,
        layout=build_state_vector_layout(composition, include_ion_fractions=True),
        rate_provider=ChargeStateRateProvider(table, multiple_ionization=multiple_ionization),
        ionization_potential_table=ip,
        cooling_model=CompositeElectronCoolingModel(
            (IonizationPotentialCoolingModel(), RadiativeCoolingModel(cooling_rate_table=photons))
        ),
    )
    return kwargs, y, photons, table


@pytest.mark.parametrize("multiple_ionization", [False, True])
def test_coupled_budget_edge_identity_and_jacobian(multiple_ionization):
    kwargs, y, photons, _ = coupled_fixture(multiple_ionization)
    kernel = EvolutionRHSKernel(**kwargs)
    rhs = kernel(0.0, y)
    plasma = runtime_plasma_state_from_ion_fractions(kwargs["composition"], y[:2], {"He": y[2:]})
    ion, rec = kwargs["rate_provider"].interpolate("He", plasma.electron_te_keV)
    ip = kwargs["ionization_potential_table"].get_ionization_potential_erg("He")
    chi = np.r_[0, np.cumsum(ip)]
    f, ne, nx = y[2:], plasma.electron_density_cm3, 2.0
    # Independently enumerate jumps, including non-adjacent IP sums.
    if ion.ndim == 1:
        ion = np.diag(ion, k=-1)
    edge_release = (
        ne
        * nx
        * (
            np.dot(f[1:] * rec, ip)
            - sum(f[q] * ion[r, q] * sum(ip[q:r]) for q in range(2) for r in range(q + 1, 3))
        )
    )
    assert edge_release == pytest.approx(-nx * chi @ rhs[2:], rel=1e-14)
    rad = kwargs["cooling_model"].models[1]
    loss = -rad.energy_source_rhs(
        0.0, plasma, kwargs["rate_provider"], prepared=rad.prepare(kwargs["composition"])
    )[0]
    assert (rhs[:2].sum() + nx * chi @ rhs[2:] + loss) == pytest.approx(0, abs=1e-32)
    assert ne == pytest.approx(nx * np.dot(np.arange(3), f))
    assert plasma.electron_te_keV == pytest.approx(2 * y[0] / (3 * ne * ERG_PER_KEV))
    jac = CoupledEvolutionJacobian(**kwargs)(0.0, y)
    for col in range(len(y)):
        h = 2e-5 * y[col] if col < 2 else 2e-6
        delta = np.zeros_like(y)
        delta[col] = h
        numerical = (kernel(0, y + delta) - kernel(0, y - delta)) / (2 * h)
        for rows in (slice(0, 2), slice(2, None)):
            scale = max(np.max(abs(numerical[rows])), 1e-100)
            assert np.max(abs(jac[rows, col] - numerical[rows])) / scale < 2e-6


def test_atomic_components_reject_mixed_database_and_release():
    kwargs, _, photon, table = coupled_fixture()
    EvolutionAtomicData(table, kwargs["ionization_potential_table"], photon)
    bad = replace(table, metadata={"database": {"family": "spex", "release": "3.08.03"}})
    with pytest.raises(ValueError, match="database does not match"):
        EvolutionAtomicData(bad, cooling_rate_table=photon)
    with pytest.raises(ValueError, match="database does not match"):
        EvolutionAtomicData(
            table, cooling_rate_table=replace(photon, metadata={"atomdb_version": "3.0.9"})
        )


def test_rhs_reuses_the_exact_network_derivative_without_reinterpolation(monkeypatch):
    import iontenp.evolution.cooling as cooling
    import iontenp.evolution.rhs as rhs_module

    kwargs, y, _, _ = coupled_fixture()
    count = []
    original = rhs_module.charge_network_edge_flux

    def network(*args, **arguments):
        count.append(1)
        return original(*args, **arguments)

    def forbidden(*args, **arguments):
        raise AssertionError("IP cooling must not evaluate a second charge derivative.")

    monkeypatch.setattr(rhs_module, "charge_network_edge_flux", network)
    monkeypatch.setattr(cooling, "element_ionization_rhs", forbidden)
    EvolutionRHSKernel(**kwargs)(0, y)
    assert len(count) == 1


def test_backend_neutral_coupled_budget_and_public_evolution():
    """Synthetic same-family fixtures use identical physics, never mixed real data."""
    from iontenp.core.plasma import make_plasma_state_from_temperatures
    from iontenp.evolution import PhysicsOptions, SolverOptions
    from iontenp.evolution.problem import _prepare_problem

    kwargs, y, photon, rates = coupled_fixture()
    outputs = []
    for family, release in (("atomdb", "3.1.3"), ("spex", "3.08.03")):
        metadata = {"database": {"family": family, "release": release}}
        own_rates = replace(rates, metadata=metadata)
        own_ip = IonizationPotentialTable(
            kwargs["ionization_potential_table"].ionization_potential_erg_by_element,
            atomdb_version=release if family == "atomdb" else "",
            metadata=metadata,
        )
        own_photon = replace(
            photon,
            metadata={
                **metadata,
                **({"atomdb_version": release} if family == "atomdb" else {}),
                "energy_band_kind": "bolometric_equivalent",
            },
        )
        data = EvolutionAtomicData(own_rates, own_ip, own_photon)
        assert data.cooling_rate_table.component_identity().database == data.database
        assert data.result_metadata()["atomic_data_cooling_rate_table_kind"].startswith(family)
        composition = kwargs["composition"]
        initial = make_plasma_state_from_temperatures(
            composition=composition, ion_fractions={"He": y[2:]}, kt_keV={"e": 1.3, "He": 2.2}
        )
        problem = _prepare_problem(
            initial=initial,
            physics=PhysicsOptions(
                atomic_data=f"{family}:{release}",
                electron_energy_losses="ionization_and_radiation",
                multiple_ionization=True,
            ),
        )
        result = _evolve(
            problem,
            t_span_s=(0, 1e9),
            t_eval_s=np.linspace(0, 1e9, 15),
            atomic_data=data,
            solver=SolverOptions(rtol=1e-9, atol=1e-18),
        )
        assert result.meta["physics"]["electron_energy_losses"] == "ionization_and_radiation"
        assert np.any(result.diagnostics["ionization_potential_release_erg_cm3_s"] > 0)
        outputs.append(result)
    np.testing.assert_array_equal(outputs[0].ion_fractions["He"], outputs[1].ion_fractions["He"])
    np.testing.assert_array_equal(outputs[0].kt_keV["e"], outputs[1].kt_keV["e"])
