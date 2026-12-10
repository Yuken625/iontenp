"""Electron cooling models for evolution solvers."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import ClassVar, Mapping, Protocol

import numpy as np
import numpy.typing as npt

from iontenp.atomic_data.ionization_potential import IonizationPotentialTable
from iontenp.core.plasma import PlasmaComposition, PlasmaState
from iontenp.evolution.charge_state_rates import ChargeStateRateProvider
from iontenp.evolution.ionization import element_ionization_rhs
from iontenp.evolution.state import RuntimePlasmaState

Array1D = npt.NDArray[np.float64]
Array2D = npt.NDArray[np.float64]
PreparedCooling = object
# v2: recombination potential release is applied only together with a photon
# loss table, which removes recombination photon energy from the electrons.
COUPLED_COOLING_ENERGY_SCHEME = "photon_loss_plus_nei_potential_release_v2"


@dataclass(frozen=True, slots=True)
class PreparedIonizationPotentialCooling:
    """Static coefficients for ionization-potential cooling.

    The cooling source term depends on dynamic ion fractions and interpolated
    ionization rates, but the element ordering, ion densities, and ionization
    potentials are fixed for a prepared problem. Those static pieces can be
    prepared once per solver/kernel construction and reused in every RHS call.
    """

    element_symbols: tuple[str, ...]
    ion_densities_cm3: Array1D
    ionization_potential_erg_by_element: tuple[Array1D, ...]
    cumulative_ionization_energy_erg_by_element: tuple[Array1D, ...]
    include_recombination_release: bool = False
    stage_energy_weights_erg_cm3: Array1D | None = None
    """``n_X chi_X[q]`` concatenated in element order (``erg cm^-3``)."""


@dataclass(frozen=True, slots=True)
class CoolingJacobianContext:
    """State derivatives shared by the analytic cooling rows of one Jacobian.

    ``charge_rows`` are the ion-fraction rows ``d(df/dt)/dy`` of the full
    network and ``ionization_rows`` the same rows with recombination removed
    (``None`` unless a prepared model asks for them). Ion fractions are
    ordered by ``element_symbols`` and sliced by ``element_slices``.
    """

    n_state: int
    n_thermal: int
    electron_index: int
    element_symbols: tuple[str, ...]
    element_slices: tuple[slice, ...]
    dne_dfrac: Array1D
    dte_deps_e: float
    dte_dne: float
    charge_rows: Array2D
    ionization_rows: Array2D | None = None


@dataclass(frozen=True, slots=True)
class PreparedCompositeCooling:
    """Prepared objects aligned with a composite cooling model."""

    parts: tuple[PreparedCooling | None, ...]


class ElectronCoolingModel(Protocol):
    """Protocol for electron-energy source/sink models.

    Only ``name`` and :meth:`energy_source_rhs` are required. Built-in models
    also provide optional capabilities that the generic evolution code looks
    up by name, so that it never branches on a model type:

    ``prepare_for_evolution(composition, *, ionization_potential_table,
    include_recombination_release)``
        Return the static prepared object passed back as ``prepared``.
        Without it the model is not prepared (``prepared=None``).
    ``electron_source_jacobian_row(*, plasma, prepared, context)``
        Return ``d(source on eps_e)/dy`` for a :class:`CoolingJacobianContext`,
        or ``None`` to request the finite-difference thermal rows. Without
        it the Jacobian always falls back to finite differences.
    ``removes_recombination_photon_energy``
        ``True`` when the model's photon loss already contains the energy of
        recombination photons, including the binding energy they carry. The
        ionization-potential term then returns the recombination potential to
        the electrons. Missing means ``False``.
    ``energy_budget_terms``
        Energy-accounting terms the model contributes (``"potential"``,
        ``"photon_loss"``), used to name the cooling budget. Missing marks a
        custom source term.
    """

    name: str

    def energy_source_rhs(
        self,
        t_s: float,
        plasma: PlasmaState | RuntimePlasmaState,
        rate_provider: ChargeStateRateProvider,
        *,
        prepared: PreparedCooling | None = None,
        interpolated_rates: Mapping[str, tuple[Array1D, Array1D]] | None = None,
    ) -> Array1D:
        """Return d(eps)/dt source terms per species."""


@dataclass
class NoCoolingModel:
    """No additional source term."""

    name: str = "none"
    removes_recombination_photon_energy: ClassVar[bool] = False
    energy_budget_terms: ClassVar[frozenset[str]] = frozenset()

    def prepare_for_evolution(self, composition: PlasmaComposition, **_: object) -> None:
        """Return no prepared data: the model has no coefficients."""
        del composition
        return None

    def electron_source_jacobian_row(
        self, *, plasma: object, prepared: object, context: CoolingJacobianContext
    ) -> Array1D:
        """Return the zero row of a vanishing source."""
        del plasma, prepared
        return np.zeros(context.n_state, dtype=np.float64)

    def energy_source_rhs(
        self,
        t_s: float,
        plasma: PlasmaState | RuntimePlasmaState,
        rate_provider: ChargeStateRateProvider,
        *,
        prepared: PreparedCooling | None = None,
        interpolated_rates: Mapping[str, tuple[Array1D, Array1D]] | None = None,
    ) -> Array1D:
        """Return a zero source vector with the species-state shape."""
        del t_s, rate_provider, prepared, interpolated_rates
        return np.zeros_like(plasma.eps_erg_cm3)


@dataclass
class IonizationPotentialCoolingModel:
    """Ionization-potential cooling term for the electron energy equation."""

    on_missing_ionization_potential: str = "raise"
    name: str = "ionization_potential"
    removes_recombination_photon_energy: ClassVar[bool] = False
    energy_budget_terms: ClassVar[frozenset[str]] = frozenset({"potential"})
    _warned_missing_elements: set[str] = field(default_factory=set, init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate how missing ionization-potential data are handled."""
        allowed = {"warn_zero", "raise", "silent_zero"}
        if self.on_missing_ionization_potential not in allowed:
            raise ValueError(f"on_missing_ionization_potential must be one of {sorted(allowed)}.")

    def _ionization_potential_erg(
        self,
        element: str,
        n_transition: int,
        ionization_potential_table: IonizationPotentialTable,
    ) -> Array1D:
        try:
            return ionization_potential_table.get_ionization_potential_erg(element)
        except KeyError as exc:
            if self.on_missing_ionization_potential == "raise":
                raise RuntimeError(f"Missing ionization potential data for {element!r}.") from exc
            if (
                self.on_missing_ionization_potential == "warn_zero"
                and element not in self._warned_missing_elements
            ):
                warnings.warn(
                    f"Ionization potentials for {element!r} are missing; using zero cooling for this element.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._warned_missing_elements.add(element)
            return np.zeros(n_transition, dtype=np.float64)

    def prepare(
        self,
        composition: PlasmaComposition,
        ionization_potential_table: IonizationPotentialTable,
        *,
        include_recombination_release: bool = False,
    ) -> PreparedIonizationPotentialCooling:
        """Align ionization potentials and densities with the plasma composition.

        ``include_recombination_release`` is set by
        :func:`prepare_electron_cooling_model` when another part of the same
        model has ``removes_recombination_photon_energy``: its photon loss
        already removes the recombination photon energy, binding energy
        included, so the potential is returned on recombination. Without
        such a term recombination energy leaves as unmodelled radiation, so
        only ionization losses are counted.
        """
        ionpot_by_element: list[Array1D] = []
        for element in composition.elements:
            ionpot_by_element.append(
                self._ionization_potential_erg(
                    element.symbol,
                    element.atomic_number,
                    ionization_potential_table,
                )
            )

        ion_densities = np.asarray(composition.ion_densities_cm3, dtype=np.float64)
        cumulative = tuple(np.concatenate(([0.0], np.cumsum(ip))) for ip in ionpot_by_element)
        stage_weights = np.concatenate(
            [float(n_x) * chi for n_x, chi in zip(ion_densities, cumulative, strict=True)]
        )
        stage_weights.setflags(write=False)
        return PreparedIonizationPotentialCooling(
            element_symbols=composition.element_symbols,
            ion_densities_cm3=ion_densities,
            ionization_potential_erg_by_element=tuple(ionpot_by_element),
            cumulative_ionization_energy_erg_by_element=cumulative,
            include_recombination_release=bool(include_recombination_release),
            stage_energy_weights_erg_cm3=stage_weights,
        )

    def energy_source_rhs(
        self,
        t_s: float,
        plasma: PlasmaState | RuntimePlasmaState,
        rate_provider: ChargeStateRateProvider,
        *,
        prepared: PreparedCooling | None = None,
        interpolated_rates: Mapping[str, tuple[Array1D, Array1D]] | None = None,
        ion_fraction_rhs: Mapping[str, Array1D] | None = None,
        ionization_fraction_rhs: Mapping[str, Array1D] | None = None,
    ) -> Array1D:
        """Return the potential source ``-sum_X n_X chi_X dot df_X/dt``.

        ``chi_X`` holds cumulative ionization potentials. With a photon-loss
        table (``include_recombination_release``), ``df_X/dt`` is the full
        network derivative: ionization stores thermal energy and recombination
        releases it, correcting the table for recombination photon energy.
        Otherwise ``df_X/dt`` contains only the ionization edges, so the term
        is a nonpositive ionization loss. The coupled RHS supplies its already
        evaluated derivatives; standalone diagnostic calls evaluate the same
        network from the supplied interpolated rates.
        """
        del t_s
        out = np.zeros_like(plasma.eps_erg_cm3)
        ie = int(plasma.electron_index)
        ne_cm3 = float(plasma.electron_density_cm3)
        te_keV = plasma.electron_te_keV
        if prepared is None:
            raise RuntimeError(
                "IonizationPotentialCoolingModel requires prepared ionization-potential "
                "coefficients. Prepare it with an IonizationPotentialTable before solving."
            )
        if not isinstance(prepared, PreparedIonizationPotentialCooling):
            raise RuntimeError("IonizationPotentialCoolingModel received invalid prepared data.")
        prepared_cooling = prepared

        with_release = prepared_cooling.include_recombination_release
        supplied = ion_fraction_rhs if with_release else ionization_fraction_rhs
        release_erg_cm3_s = 0.0
        for element, n_x_cm3, chi in zip(
            prepared_cooling.element_symbols,
            prepared_cooling.ion_densities_cm3,
            prepared_cooling.cumulative_ionization_energy_erg_by_element,
        ):
            if supplied is not None:
                df_dt = supplied[element]
            else:
                ion_rate, rec_rate = (
                    rate_provider.interpolate(element, te_keV)
                    if interpolated_rates is None
                    else interpolated_rates[element]
                )
                df_dt = element_ionization_rhs(
                    plasma.ion_fractions[element],
                    ne_cm3,
                    ion_rate,
                    rec_rate if with_release else np.zeros_like(rec_rate),
                )
            release_erg_cm3_s -= float(n_x_cm3) * float(np.dot(chi, df_dt))

        out[ie] = release_erg_cm3_s
        return out

    def prepare_for_evolution(
        self,
        composition: PlasmaComposition,
        *,
        ionization_potential_table: IonizationPotentialTable | None = None,
        include_recombination_release: bool = False,
        **_: object,
    ) -> PreparedIonizationPotentialCooling:
        """Prepare with the evolution's ionization potentials."""
        if ionization_potential_table is None:
            raise ValueError("Ionization-potential cooling requires ionization_potential_table.")
        return self.prepare(
            composition,
            ionization_potential_table,
            include_recombination_release=include_recombination_release,
        )

    def electron_source_jacobian_row(
        self,
        *,
        plasma: object,
        prepared: PreparedCooling | None,
        context: CoolingJacobianContext,
    ) -> Array1D:
        """Return ``d(-sum_X n_X chi_X . df_X/dt)/dy`` from the network rows."""
        del plasma
        if not isinstance(prepared, PreparedIonizationPotentialCooling):
            raise RuntimeError("IonizationPotentialCoolingModel received invalid prepared data.")
        # The source -sum_X n_X chi_X . df_X/dt is linear in the network
        # rows; without a photon table those rows hold ionization edges only.
        rows = (
            context.charge_rows
            if prepared.include_recombination_release
            else context.ionization_rows
        )
        if rows is None:
            raise RuntimeError("Ionization-only network rows were not assembled.")
        weights = prepared.stage_energy_weights_erg_cm3
        if weights is None:
            weights = np.concatenate(
                [
                    float(n_x) * chi
                    for n_x, chi in zip(
                        prepared.ion_densities_cm3,
                        prepared.cumulative_ionization_energy_erg_by_element,
                        strict=True,
                    )
                ]
            )
        return -(weights @ rows)


@dataclass(frozen=True)
class CompositeElectronCoolingModel:
    """Sum multiple electron cooling models as one source term."""

    models: tuple[ElectronCoolingModel, ...]
    name: str = "composite"

    def __post_init__(self) -> None:
        """Require at least one component and derive a diagnostic model name."""
        if not self.models:
            raise ValueError("CompositeElectronCoolingModel requires at least one model.")
        object.__setattr__(
            self,
            "name",
            "+".join(getattr(model, "name", type(model).__name__) for model in self.models),
        )

    @property
    def removes_recombination_photon_energy(self) -> bool:
        """Whether any part removes the recombination photon energy."""
        return any(removes_recombination_photon_energy(part) for part in self.models)

    @property
    def energy_budget_terms(self) -> frozenset[str] | None:
        """Union of the parts' terms, or ``None`` if a part is a custom term."""
        terms: set[str] = set()
        for part in self.models:
            part_terms = getattr(part, "energy_budget_terms", None)
            if part_terms is None:
                return None
            terms.update(part_terms)
        return frozenset(terms)

    def prepare_for_evolution(
        self,
        composition: PlasmaComposition,
        *,
        include_recombination_release: bool = False,
        **kwargs: object,
    ) -> PreparedCompositeCooling:
        """Prepare every part with the release decided for the whole model."""
        return PreparedCompositeCooling(
            tuple(
                prepare_electron_cooling_model(
                    part,
                    composition,
                    include_recombination_release=include_recombination_release,
                    **kwargs,
                )
                for part in self.models
            )
        )

    def electron_source_jacobian_row(
        self,
        *,
        plasma: object,
        prepared: PreparedCooling | None,
        context: CoolingJacobianContext,
    ) -> Array1D | None:
        """Sum the parts' rows; ``None`` if any part has no analytic row."""
        if not isinstance(prepared, PreparedCompositeCooling):
            raise RuntimeError("Composite cooling received invalid prepared data.")
        total = np.zeros(context.n_state, dtype=np.float64)
        for part, part_prepared in zip(self.models, prepared.parts, strict=True):
            row = electron_cooling_jacobian_row(
                part, plasma=plasma, prepared=part_prepared, context=context
            )
            if row is None:
                return None
            total += row
        return total

    def energy_source_rhs(
        self,
        t_s: float,
        plasma: PlasmaState | RuntimePlasmaState,
        rate_provider: ChargeStateRateProvider,
        *,
        prepared: PreparedCooling | None = None,
        interpolated_rates: Mapping[str, tuple[Array1D, Array1D]] | None = None,
    ) -> Array1D:
        """Sum the species-wise source vectors of all prepared component models."""
        if not isinstance(prepared, PreparedCompositeCooling):
            raise RuntimeError("CompositeElectronCoolingModel received invalid prepared data.")
        out = np.zeros_like(plasma.eps_erg_cm3)
        for model, prepared_part in zip(self.models, prepared.parts, strict=True):
            out += model.energy_source_rhs(
                t_s=t_s,
                plasma=plasma,
                rate_provider=rate_provider,
                prepared=prepared_part,
                interpolated_rates=interpolated_rates,
            )
        return out


Eq12IonizationCoolingModel = IonizationPotentialCoolingModel


def ionization_potential_edge_energies(
    prepared: PreparedIonizationPotentialCooling,
    source_index: npt.NDArray[np.int64],
    destination_index: npt.NDArray[np.int64],
) -> Array1D:
    """Return ``n_X (chi_dst - chi_src)`` of every network edge in ``erg cm^-3``.

    Indices refer to the ion-fraction block in composition order. Ionization
    edges carry a positive energy and recombination edges a negative one.
    """
    weights = prepared.stage_energy_weights_erg_cm3
    if weights is None:
        raise RuntimeError("Prepared ionization-potential cooling lacks stage weights.")
    energies = weights[destination_index] - weights[source_index]
    energies.setflags(write=False)
    return energies


def ionization_potential_source_from_edge_flux(
    edge_energies_erg_cm3: Array1D,
    edge_flux_s: Array1D,
) -> float:
    """Return the electron source ``-sum_X n_X chi_X . df_X/dt`` in ``erg cm^-3 s^-1``.

    Edge form of :meth:`IonizationPotentialCoolingModel.energy_source_rhs`:
    ``df/dt`` is the divergence of the edge fluxes, so
    ``chi . df/dt = sum_e flux_e (chi_dst - chi_src)`` exactly. Pass the
    ionization-edge fluxes only (recombination set to zero) unless the
    model includes the recombination release. Each edge enters once, which
    avoids the cancellation between stage inflow and outflow.
    """
    return -float(np.dot(edge_energies_erg_cm3, edge_flux_s))


def coupled_cooling_source_rhs(
    *,
    model: ElectronCoolingModel,
    prepared: PreparedCooling | None,
    ion_fraction_rhs: Mapping[str, Array1D],
    ionization_fraction_rhs: Mapping[str, Array1D] | None = None,
    **kwargs,
) -> Array1D:
    """Share the NEI derivative with built-in IP terms, preserving custom APIs.

    ``ionization_fraction_rhs`` optionally supplies the ionization-edge-only
    derivative used by ionization-potential cooling without a photon table.
    """
    if isinstance(model, CompositeElectronCoolingModel):
        if not isinstance(prepared, PreparedCompositeCooling):
            raise RuntimeError("Composite cooling received invalid prepared data.")
        return sum(
            (
                coupled_cooling_source_rhs(
                    model=part,
                    prepared=part_prepared,
                    ion_fraction_rhs=ion_fraction_rhs,
                    ionization_fraction_rhs=ionization_fraction_rhs,
                    **kwargs,
                )
                for part, part_prepared in zip(model.models, prepared.parts, strict=True)
            ),
            np.zeros_like(kwargs["plasma"].eps_erg_cm3),
        )
    if isinstance(model, IonizationPotentialCoolingModel):
        return model.energy_source_rhs(
            prepared=prepared,
            ion_fraction_rhs=ion_fraction_rhs,
            ionization_fraction_rhs=ionization_fraction_rhs,
            **kwargs,
        )
    return model.energy_source_rhs(prepared=prepared, **kwargs)


def removes_recombination_photon_energy(model: ElectronCoolingModel) -> bool:
    """Return whether the model's photon loss contains the recombination photon energy."""
    return bool(getattr(model, "removes_recombination_photon_energy", False))


def cooling_energy_budget(model: ElectronCoolingModel) -> str:
    """Describe the actual prepared source terms, including user overrides."""
    terms = getattr(model, "energy_budget_terms", None)
    if terms is None or not terms <= {"potential", "photon_loss"}:
        return "custom_source_terms"
    potential = "potential" in terms
    photons = "photon_loss" in terms
    if potential and photons:
        return "photon_loss_plus_potential_release"
    if potential:
        return "ionization_potential_loss_only"
    if photons:
        return "photon_loss_only_diagnostic"
    return "coulomb_only"


def prepare_electron_cooling_model(
    model: ElectronCoolingModel,
    composition: PlasmaComposition,
    *,
    ionization_potential_table: IonizationPotentialTable | None = None,
    include_recombination_release: bool | None = None,
) -> PreparedCooling | None:
    """Prepare static coefficients for one cooling model.

    Recombination potential release is enabled exactly when the top-level
    model removes the recombination photon energy
    (:func:`removes_recombination_photon_energy`). A model without
    ``prepare_for_evolution`` is not prepared.
    """
    if include_recombination_release is None:
        include_recombination_release = removes_recombination_photon_energy(model)
    prepare = getattr(model, "prepare_for_evolution", None)
    if prepare is None:
        return None
    return prepare(
        composition,
        ionization_potential_table=ionization_potential_table,
        include_recombination_release=include_recombination_release,
    )


def electron_cooling_jacobian_row(
    model: ElectronCoolingModel,
    *,
    plasma: object,
    prepared: PreparedCooling | None,
    context: CoolingJacobianContext,
) -> Array1D | None:
    """Return the model's analytic ``d(source on eps_e)/dy``, else ``None``."""
    row = getattr(model, "electron_source_jacobian_row", None)
    if row is None:
        return None
    return row(plasma=plasma, prepared=prepared, context=context)


def requires_ionization_only_rhs(prepared: PreparedCooling | None) -> bool:
    """Return whether prepared IP cooling needs the ionization-edge-only RHS."""
    if isinstance(prepared, PreparedIonizationPotentialCooling):
        return not prepared.include_recombination_release
    if isinstance(prepared, PreparedCompositeCooling):
        return any(requires_ionization_only_rhs(part) for part in prepared.parts)
    return False


def electron_cooling_source_terms(
    *,
    model: ElectronCoolingModel,
    t_s: float,
    plasma: PlasmaState | RuntimePlasmaState,
    rate_provider: ChargeStateRateProvider,
    prepared: PreparedCooling | None,
    interpolated_rates: Mapping[str, tuple[Array1D, Array1D]] | None = None,
) -> dict[str, Array1D]:
    """Return individual electron-cooling source terms by model name."""
    if isinstance(model, NoCoolingModel):
        return {}
    if isinstance(model, CompositeElectronCoolingModel):
        if not isinstance(prepared, PreparedCompositeCooling):
            raise RuntimeError("Composite cooling diagnostics received invalid prepared data.")
        out: dict[str, Array1D] = {}
        for part, prepared_part in zip(model.models, prepared.parts, strict=True):
            out.update(
                electron_cooling_source_terms(
                    model=part,
                    t_s=t_s,
                    plasma=plasma,
                    rate_provider=rate_provider,
                    prepared=prepared_part,
                    interpolated_rates=interpolated_rates,
                )
            )
        return out
    return {
        model.name: model.energy_source_rhs(
            t_s=t_s,
            plasma=plasma,
            rate_provider=rate_provider,
            prepared=prepared,
            interpolated_rates=interpolated_rates,
        )
    }


__all__ = [
    "ElectronCoolingModel",
    "Eq12IonizationCoolingModel",
    "CompositeElectronCoolingModel",
    "IonizationPotentialCoolingModel",
    "NoCoolingModel",
    "PreparedCompositeCooling",
    "PreparedIonizationPotentialCooling",
    "requires_ionization_only_rhs",
    "CoolingJacobianContext",
    "cooling_energy_budget",
    "electron_cooling_jacobian_row",
    "electron_cooling_source_terms",
    "ionization_potential_edge_energies",
    "ionization_potential_source_from_edge_flux",
    "prepare_electron_cooling_model",
    "removes_recombination_photon_energy",
]
