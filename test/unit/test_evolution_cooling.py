from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest

from iontenp.atomic_data import ChargeStateRateTable, CoolingRateTable, IonizationPotentialTable
from iontenp.atomic_data.charge_state_rates import K_PER_KEV
from iontenp.core.constants import get_element
from iontenp.core.plasma import PlasmaComposition
from iontenp.evolution.charge_state_rates import ChargeStateRateProvider
from iontenp.evolution.cooling import (
    CompositeElectronCoolingModel,
    IonizationPotentialCoolingModel,
    NoCoolingModel,
    cooling_energy_budget,
    prepare_electron_cooling_model,
    removes_recombination_photon_energy,
)
from iontenp.evolution.electron_energy_losses import (
    BUILTIN_COOLING_TERM_NAMES,
    build_electron_cooling_model,
)
from iontenp.evolution.radiative_cooling import RadiativeCoolingModel
from iontenp.evolution.state import runtime_plasma_state_from_ion_fractions


def _rate_provider(
    ionization_cm3_s: dict[str, np.ndarray],
    recombination_cm3_s: dict[str, np.ndarray],
) -> ChargeStateRateProvider:
    return ChargeStateRateProvider(
        table=ChargeStateRateTable(
            te_grid_K=np.asarray([1.0], dtype=np.float64) * K_PER_KEV,
            ionization_cm3_s=ionization_cm3_s,
            recombination_cm3_s=recombination_cm3_s,
        )
    )


def _cooling_table() -> CoolingRateTable:
    return CoolingRateTable(
        te_grid_keV=np.asarray([0.1, 10.0], dtype=np.float64),
        energy_edges_keV=np.asarray([1.0e-5, 1.0e3], dtype=np.float64),
        components={
            "total": {
                "H": np.asarray([[2.0e-23, 4.0e-23], [8.0e-23, 1.6e-22]], dtype=np.float64),
                "He": np.asarray(
                    [
                        [1.0e-23, 2.0e-23],
                        [3.0e-23, 6.0e-23],
                        [5.0e-23, 1.0e-22],
                    ],
                    dtype=np.float64,
                ),
            }
        },
        metadata={
            "atomdb_version": "test-atomdb",
            "energy_band_kind": "bolometric_equivalent",
        },
    )


def test_ionization_potential_cooling_matches_expected_source_term():
    composition = PlasmaComposition(
        elements=(get_element("H"), get_element("He")),
        ion_densities_cm3=np.asarray([2.0, 3.0], dtype=np.float64),
    )
    plasma = runtime_plasma_state_from_ion_fractions(
        composition,
        eps_erg_cm3=np.asarray([6.0, 3.0, 4.0], dtype=np.float64),
        ion_fractions={
            "H": np.asarray([0.25, 0.75], dtype=np.float64),
            "He": np.asarray([0.2, 0.3, 0.5], dtype=np.float64),
        },
    )
    rate_provider = _rate_provider(
        ionization_cm3_s={
            "H": np.asarray([[10.0]], dtype=np.float64),
            "He": np.asarray([[20.0, 30.0]], dtype=np.float64),
        },
        recombination_cm3_s={
            "H": np.asarray([[1.0]], dtype=np.float64),
            "He": np.asarray([[2.0, 3.0]], dtype=np.float64),
        },
    )
    ionization_potential = IonizationPotentialTable(
        ionization_potential_erg_by_element={
            "H": np.asarray([100.0], dtype=np.float64),
            "He": np.asarray([200.0, 400.0], dtype=np.float64),
        },
    )
    model = IonizationPotentialCoolingModel()
    ne = plasma.electron_density_cm3

    # Without a photon table only ionization edges remove electron energy.
    loss_only = model.energy_source_rhs(
        t_s=0.0,
        plasma=plasma,
        rate_provider=rate_provider,
        prepared=model.prepare(composition, ionization_potential),
    )
    expected = np.zeros_like(plasma.eps_erg_cm3)
    expected[0] = -ne * (
        2.0 * 100.0 * 10.0 * 0.25 + 3.0 * (200.0 * 20.0 * 0.2 + 400.0 * 30.0 * 0.3)
    )
    assert np.allclose(loss_only, expected)
    assert loss_only[0] <= 0.0

    # With a photon table, recombination releases the potential energy.
    with_release = model.energy_source_rhs(
        t_s=0.0,
        plasma=plasma,
        rate_provider=rate_provider,
        prepared=model.prepare(
            composition, ionization_potential, include_recombination_release=True
        ),
    )
    expected_cooling = ne * (
        2.0 * 100.0 * (10.0 * 0.25 - 1.0 * 0.75)
        + 3.0 * (200.0 * (20.0 * 0.2 - 2.0 * 0.3) + 400.0 * (30.0 * 0.3 - 3.0 * 0.5))
    )
    expected[0] = -expected_cooling
    assert np.allclose(with_release, expected)


def test_ionization_potential_cooling_reuses_prepared_coefficients():
    composition = PlasmaComposition(
        elements=(get_element("H"),),
        ion_densities_cm3=np.asarray([1.0], dtype=np.float64),
    )
    plasma = runtime_plasma_state_from_ion_fractions(
        composition,
        eps_erg_cm3=np.asarray([4.0, 2.0], dtype=np.float64),
        ion_fractions={"H": np.asarray([0.4, 0.6], dtype=np.float64)},
    )
    rate_provider = _rate_provider(
        ionization_cm3_s={"H": np.asarray([[5.0]], dtype=np.float64)},
        recombination_cm3_s={"H": np.asarray([[1.0]], dtype=np.float64)},
    )
    ionization_potential = IonizationPotentialTable(
        ionization_potential_erg_by_element={"H": np.asarray([50.0], dtype=np.float64)},
    )
    model = IonizationPotentialCoolingModel()
    prepared = model.prepare(composition, ionization_potential)

    first = model.energy_source_rhs(
        t_s=0.0,
        plasma=plasma,
        rate_provider=rate_provider,
        prepared=prepared,
    )
    second = model.energy_source_rhs(
        t_s=1.0,
        plasma=plasma,
        rate_provider=rate_provider,
        prepared=prepared,
    )

    assert np.allclose(first, second)
    assert prepared.element_symbols == ("H",)


def test_ionization_potential_cooling_uses_preinterpolated_rates():
    composition = PlasmaComposition(
        elements=(get_element("H"),),
        ion_densities_cm3=np.asarray([1.0], dtype=np.float64),
    )
    plasma = runtime_plasma_state_from_ion_fractions(
        composition,
        eps_erg_cm3=np.asarray([4.0, 2.0], dtype=np.float64),
        ion_fractions={"H": np.asarray([0.4, 0.6], dtype=np.float64)},
    )
    ionization_potential = IonizationPotentialTable(
        ionization_potential_erg_by_element={"H": np.asarray([50.0], dtype=np.float64)},
    )
    model = IonizationPotentialCoolingModel()
    prepared = model.prepare(composition, ionization_potential)

    class _RateProviderSentinel:
        def interpolate(self, element, te_keV):
            raise AssertionError(
                "interpolate should not be called when preinterpolated rates are given"
            )

    source = model.energy_source_rhs(
        t_s=0.0,
        plasma=plasma,
        rate_provider=_RateProviderSentinel(),  # type: ignore[arg-type]
        prepared=prepared,
        interpolated_rates={
            "H": (
                np.asarray([5.0], dtype=np.float64),
                np.asarray([1.0], dtype=np.float64),
            )
        },
    )

    expected = np.zeros_like(plasma.eps_erg_cm3)
    expected[0] = -plasma.electron_density_cm3 * 50.0 * 5.0 * 0.4
    assert np.allclose(source, expected)


def test_radiative_cooling_matches_provider_density_scaling():
    composition = PlasmaComposition(
        elements=(get_element("H"), get_element("He")),
        ion_densities_cm3=np.asarray([2.0, 3.0], dtype=np.float64),
    )
    plasma = runtime_plasma_state_from_ion_fractions(
        composition,
        eps_erg_cm3=np.asarray([6.0, 3.0, 4.0], dtype=np.float64),
        ion_fractions={
            "H": np.asarray([0.25, 0.75], dtype=np.float64),
            "He": np.asarray([0.2, 0.3, 0.5], dtype=np.float64),
        },
    )
    model = RadiativeCoolingModel(cooling_rate_table=_cooling_table())
    assert model.temperature_policy == "endpoint"
    prepared = model.prepare(composition)
    source = model.energy_source_rhs(
        t_s=0.0,
        plasma=plasma,
        rate_provider=_rate_provider(
            ionization_cm3_s={
                "H": np.asarray([[1.0]], dtype=np.float64),
                "He": np.asarray([[1.0, 1.0]], dtype=np.float64),
            },
            recombination_cm3_s={
                "H": np.asarray([[1.0]], dtype=np.float64),
                "He": np.asarray([[1.0, 1.0]], dtype=np.float64),
            },
        ),
        prepared=prepared,
    )

    h_kernel = np.asarray([4.0e-23, 1.6e-22])
    he_kernel = np.asarray([2.0e-23, 6.0e-23, 1.0e-22])
    expected_rate = plasma.electron_density_cm3 * (
        2.0 * float(np.dot([0.25, 0.75], h_kernel))
        + 3.0 * float(np.dot([0.2, 0.3, 0.5], he_kernel))
    )
    expected = np.zeros_like(plasma.eps_erg_cm3)
    expected[0] = -expected_rate
    assert np.allclose(source, expected)


def test_radiative_cooling_rhs_accepts_negative_solver_trial_fractions():
    composition = PlasmaComposition(
        elements=(get_element("He"),),
        ion_densities_cm3=np.asarray([3.0], dtype=np.float64),
    )
    plasma = runtime_plasma_state_from_ion_fractions(
        composition,
        eps_erg_cm3=np.asarray([6.0, 4.0], dtype=np.float64),
        ion_fractions={"He": np.asarray([0.2, 0.9, -0.1], dtype=np.float64)},
    )
    table = CoolingRateTable(
        te_grid_keV=np.asarray([0.1, 10.0], dtype=np.float64),
        energy_edges_keV=np.asarray([1.0e-5, 1.0e3], dtype=np.float64),
        components={
            "total": {
                "He": np.asarray(
                    [
                        [1.0e-23, 2.0e-23],
                        [2.0e-23, 4.0e-23],
                        [np.nan, np.nan],
                    ],
                    dtype=np.float64,
                ),
            }
        },
        metadata={
            "atomdb_version": "test-atomdb",
            "energy_band_kind": "bolometric_equivalent",
        },
    )
    model = RadiativeCoolingModel(cooling_rate_table=table)
    prepared = model.prepare(composition)

    source = model.energy_source_rhs(
        t_s=0.0,
        plasma=plasma,
        rate_provider=_rate_provider(
            ionization_cm3_s={"He": np.asarray([[1.0, 1.0]], dtype=np.float64)},
            recombination_cm3_s={"He": np.asarray([[1.0, 1.0]], dtype=np.float64)},
        ),
        prepared=prepared,
    )

    kernel = np.asarray([2.0e-23, 4.0e-23, 0.0], dtype=np.float64)
    expected_rate = plasma.electron_density_cm3 * 3.0 * float(np.dot([0.2, 0.9, -0.1], kernel))
    expected = np.zeros_like(plasma.eps_erg_cm3)
    expected[0] = -expected_rate
    assert np.allclose(source, expected)
    with pytest.raises(ValueError, match="finite and non-negative"):
        prepared.provider.cooling_rate_erg_cm3_s(
            te_keV=float(plasma.electron_te_keV),
            electron_density_cm3=float(plasma.electron_density_cm3),
            ion_densities_cm3={"He": 3.0},
            ion_fractions=plasma.ion_fractions,
        )


def test_radiative_cooling_rejects_missing_active_element():
    composition = PlasmaComposition(
        elements=(get_element("O"),),
        ion_densities_cm3=np.asarray([1.0], dtype=np.float64),
    )
    model = RadiativeCoolingModel(cooling_rate_table=_cooling_table())

    with pytest.raises(ValueError, match="missing active elements"):
        model.prepare(composition)


@pytest.mark.parametrize("bad_step", [0.0, -1e-6, 1.0, np.inf, np.nan])
def test_radiative_cooling_rejects_invalid_temperature_step(bad_step):
    with pytest.raises(ValueError, match="te_fd_relstep"):
        RadiativeCoolingModel(cooling_rate_table=_cooling_table(), te_fd_relstep=bad_step)


def _h_he_composition() -> PlasmaComposition:
    return PlasmaComposition(
        elements=(get_element("H"), get_element("He")),
        ion_densities_cm3=np.asarray([2.0, 3.0], dtype=np.float64),
    )


def _ionization_potentials() -> IonizationPotentialTable:
    return IonizationPotentialTable(
        ionization_potential_erg_by_element={
            "H": np.asarray([2.0e-11], dtype=np.float64),
            "He": np.asarray([4.0e-11, 8.0e-11], dtype=np.float64),
        },
    )


@dataclass
class _PhotonLossStandIn:
    """A custom term that declares it removes recombination photon energy."""

    name: str = "custom_photons"
    removes_recombination_photon_energy = True

    def energy_source_rhs(self, t_s, plasma, rate_provider, **_):
        return np.zeros_like(plasma.eps_erg_cm3)


def test_recombination_release_follows_the_model_capability_not_its_type():
    composition = _h_he_composition()
    ionpot = _ionization_potentials()
    radiative = RadiativeCoolingModel(cooling_rate_table=_cooling_table())
    ip = IonizationPotentialCoolingModel()
    assert removes_recombination_photon_energy(radiative)
    assert not removes_recombination_photon_energy(ip)
    for photons in (radiative, _PhotonLossStandIn()):
        model = CompositeElectronCoolingModel((ip, photons))
        prepared = prepare_electron_cooling_model(
            model, composition, ionization_potential_table=ionpot
        )
        assert removes_recombination_photon_energy(model)
        assert prepared.parts[0].include_recombination_release is True
    prepared_ip = prepare_electron_cooling_model(ip, composition, ionization_potential_table=ionpot)
    assert prepared_ip.include_recombination_release is False
    # A custom part without prepare_for_evolution is not prepared.
    assert prepared.parts[1] is None


def test_cooling_energy_budget_reads_declared_terms():
    radiative = RadiativeCoolingModel(cooling_rate_table=_cooling_table())
    ip = IonizationPotentialCoolingModel()
    assert cooling_energy_budget(NoCoolingModel()) == "coulomb_only"
    assert cooling_energy_budget(ip) == "ionization_potential_loss_only"
    assert cooling_energy_budget(radiative) == "photon_loss_only_diagnostic"
    assert (
        cooling_energy_budget(CompositeElectronCoolingModel((ip, radiative)))
        == "photon_loss_plus_potential_release"
    )
    assert cooling_energy_budget(_PhotonLossStandIn()) == "custom_source_terms"
    assert (
        cooling_energy_budget(CompositeElectronCoolingModel((ip, _PhotonLossStandIn())))
        == "custom_source_terms"
    )


def _atomic_data(*, ionization_potentials=True, cooling=True):
    # The builder reads only the optional tables of the resolved atomic data.
    return SimpleNamespace(
        ionization_potential_table=_ionization_potentials() if ionization_potentials else None,
        cooling_rate_table=_cooling_table() if cooling else None,
    )


def test_build_electron_cooling_model_follows_the_losses_catalog():
    composition = _h_he_composition()
    data = _atomic_data()
    assert BUILTIN_COOLING_TERM_NAMES == ("ionization_potential", "radiative")
    assert isinstance(build_electron_cooling_model("none", data, composition), NoCoolingModel)
    assert isinstance(
        build_electron_cooling_model("ionization", data, composition),
        IonizationPotentialCoolingModel,
    )
    both = build_electron_cooling_model("ionization_and_radiation", data, composition)
    assert isinstance(both, CompositeElectronCoolingModel)
    assert [part.name for part in both.models] == list(BUILTIN_COOLING_TERM_NAMES)
    assert both.models[1].cooling_rate_table is data.cooling_rate_table


def test_build_electron_cooling_model_reports_missing_tables():
    composition = _h_he_composition()
    with pytest.raises(ValueError, match="ionization potentials"):
        build_electron_cooling_model(
            "ionization", _atomic_data(ionization_potentials=False), composition
        )
    with pytest.raises(ValueError, match="cooling-rate table"):
        build_electron_cooling_model(
            "ionization_and_radiation", _atomic_data(cooling=False), composition
        )
    oxygen = PlasmaComposition(
        elements=(get_element("O"),), ion_densities_cm3=np.asarray([1.0], dtype=np.float64)
    )
    with pytest.raises(ValueError, match="missing active elements"):
        build_electron_cooling_model("ionization_and_radiation", _atomic_data(), oxygen)
