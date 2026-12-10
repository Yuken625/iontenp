"""Initial ion-fraction construction for evolution problems."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Mapping

import numpy as np
import numpy.typing as npt

from iontenp.atomic_data.identity import AtomicDatabaseIdentity
from iontenp.atomic_data.registry import activated_atomdb_version
from iontenp.core.constants import Element
from iontenp.core.plasma import PlasmaComposition

Array1D = npt.NDArray[np.float64]
InitialIonizationMode = Literal["singly_ionized", "fractions", "cie"]


def resolve_initial_ion_fractions(
    *,
    mode: InitialIonizationMode,
    elements: tuple[Element, ...],
    initial_ion_fractions: Mapping[str, npt.ArrayLike] | None = None,
    cie_kT_keV: float | None = None,
    cie_atomdb_version: str | None = None,
) -> dict[str, Array1D]:
    """Resolve an initial-ionization specification to normalized fractions."""
    if mode == "singly_ionized":
        if (
            initial_ion_fractions is not None
            or cie_kT_keV is not None
            or cie_atomdb_version is not None
        ):
            raise ValueError(
                "initial_ionization='singly_ionized' does not accept "
                "initial_ion_fractions, cie_kT_keV, or cie_atomdb_version."
            )
        return _singly_ionized_fractions(elements)

    if mode == "fractions":
        if initial_ion_fractions is None:
            raise ValueError("initial_ionization='fractions' requires initial_ion_fractions.")
        if cie_kT_keV is not None or cie_atomdb_version is not None:
            raise ValueError(
                "initial_ionization='fractions' does not accept cie_kT_keV or cie_atomdb_version."
            )
        return _explicit_ion_fractions(
            elements=elements,
            initial_ion_fractions=initial_ion_fractions,
        )

    if mode == "cie":
        if initial_ion_fractions is not None:
            raise ValueError("initial_ionization='cie' does not accept initial_ion_fractions.")
        if cie_kT_keV is None:
            raise ValueError("initial_ionization='cie' requires cie_kT_keV.")
        if not np.isfinite(float(cie_kT_keV)) or float(cie_kT_keV) <= 0.0:
            raise ValueError("cie_kT_keV must be positive and finite.")
        version = _resolved_cie_atomdb_version(cie_atomdb_version)
        return _cie_ion_fractions(
            elements=elements,
            cie_kT_keV=float(cie_kT_keV),
            atomdb_version=version,
        )

    raise ValueError("initial_ionization must be one of 'singly_ionized', 'fractions', or 'cie'.")


def _singly_ionized_fractions(elements: tuple[Element, ...]) -> dict[str, Array1D]:
    fractions: dict[str, Array1D] = {}
    for element in elements:
        frac = np.zeros(element.atomic_number + 1, dtype=np.float64)
        frac[1] = 1.0
        fractions[element.symbol] = frac
    return fractions


def _resolved_cie_atomdb_version(version: str | None) -> str:
    if version is None:
        raise ValueError("CIE initialization requires the concrete run-level AtomDB version.")
    resolved = str(version)
    if resolved.strip() == "":
        raise ValueError("cie_atomdb_version must not be empty.")
    return resolved


def _return_pyatomdb_cie_ionbal(
    *,
    Z: int,
    kT_keV: float,
    atomdb_version: str,
) -> Array1D:
    from pyatomdb.apec import return_ionbal

    return np.asarray(return_ionbal(Z, kT_keV, teunit="keV"), dtype=np.float64)


def _cie_ion_fractions(
    *,
    elements: tuple[Element, ...],
    cie_kT_keV: float,
    atomdb_version: str,
) -> dict[str, Array1D]:
    fractions: dict[str, Array1D] = {}
    with activated_atomdb_version(atomdb_version, allow_download=False):
        for element in elements:
            frac = _return_pyatomdb_cie_ionbal(
                Z=element.atomic_number,
                kT_keV=cie_kT_keV,
                atomdb_version=atomdb_version,
            )
            fractions[element.symbol] = _validated_normalized_cie_fraction(
                element=element,
                fraction=frac,
            )
    return fractions


def _validated_normalized_cie_fraction(
    *,
    element: Element,
    fraction: npt.ArrayLike,
) -> Array1D:
    expected_shape = (element.atomic_number + 1,)
    frac = np.asarray(fraction, dtype=np.float64)
    if frac.shape != expected_shape:
        raise ValueError(
            f"CIE ion balance for {element.symbol!r} must have shape {expected_shape}."
        )
    if np.any(~np.isfinite(frac)):
        raise ValueError(f"CIE ion balance for {element.symbol!r} contains non-finite values.")
    if np.any(frac < 0.0):
        raise ValueError(f"CIE ion balance for {element.symbol!r} must be non-negative.")
    total = float(np.sum(frac))
    if total <= 0.0:
        raise ValueError(f"CIE ion balance for {element.symbol!r} has non-positive total.")
    return (frac / total).astype(np.float64)


def _explicit_ion_fractions(
    *,
    elements: tuple[Element, ...],
    initial_ion_fractions: Mapping[str, npt.ArrayLike],
) -> dict[str, Array1D]:
    required = {element.symbol for element in elements}
    provided = set(initial_ion_fractions)
    missing = sorted(required - provided)
    extra = sorted(provided - required)
    if missing:
        raise ValueError(f"initial_ion_fractions is missing elements: {missing}.")
    if extra:
        raise ValueError(f"initial_ion_fractions contains inactive elements: {extra}.")

    fractions: dict[str, Array1D] = {}
    for element in elements:
        expected_shape = (element.atomic_number + 1,)
        frac = np.asarray(initial_ion_fractions[element.symbol], dtype=np.float64)
        if frac.shape != expected_shape:
            raise ValueError(
                f"initial_ion_fractions[{element.symbol!r}] must have shape {expected_shape}."
            )
        if np.any(~np.isfinite(frac)):
            raise ValueError(
                f"initial_ion_fractions[{element.symbol!r}] contains non-finite values."
            )
        if np.any(frac < 0.0):
            raise ValueError(f"initial_ion_fractions[{element.symbol!r}] must be non-negative.")
        total = float(np.sum(frac))
        if not np.isclose(total, 1.0, rtol=1e-8, atol=1e-12):
            raise ValueError(
                f"initial_ion_fractions[{element.symbol!r}] must sum to 1.0, got {total}."
            )
        fractions[element.symbol] = (frac / total).astype(np.float64)
    return fractions


@dataclass(frozen=True)
class InitialIonization:
    """Validated ``initial_ionization`` argument.

    ``mode`` is ``"singly_ionized"``, ``"cie"`` (with ``cie_kt_keV``, the
    ion-balance temperature in keV, which is not the post-shock temperature),
    or ``"fractions"`` (with element-keyed charge-state ``fractions``).
    """

    mode: Literal["singly_ionized", "cie", "fractions"]
    fractions: Mapping[str, npt.ArrayLike] | None = None
    cie_kt_keV: float | None = None

    @classmethod
    def from_arguments(
        cls,
        initial_ionization: str | Mapping[str, npt.ArrayLike],
        initial_cie_kt_keV: float | None,
    ) -> "InitialIonization":
        """Validate the public ``initial_ionization`` and ``initial_cie_kt_keV``."""
        if isinstance(initial_ionization, Mapping):
            mode, fractions = "fractions", dict(initial_ionization)
        elif initial_ionization in {"singly_ionized", "cie"}:
            mode, fractions = str(initial_ionization), None
        else:
            raise ValueError(
                "initial_ionization must be 'singly_ionized', 'cie', or a mapping from element "
                f"symbol to charge-state fractions; got {initial_ionization!r}."
            )
        if mode == "cie":
            if initial_cie_kt_keV is None:
                raise ValueError("initial_ionization='cie' requires initial_cie_kt_keV.")
            if not math.isfinite(float(initial_cie_kt_keV)) or float(initial_cie_kt_keV) <= 0.0:
                raise ValueError("initial_cie_kt_keV must be positive and finite.")
            return cls(mode="cie", cie_kt_keV=float(initial_cie_kt_keV))
        if initial_cie_kt_keV is not None:
            raise ValueError("initial_cie_kt_keV applies only to initial_ionization='cie'.")
        return cls(mode=mode, fractions=fractions)  # type: ignore[arg-type]

    def resolve(
        self,
        composition: PlasmaComposition,
        atomic_database: AtomicDatabaseIdentity,
    ) -> dict[str, npt.NDArray[np.float64]]:
        """Return normalized element-keyed fractions for ``composition``."""
        if self.mode == "cie" and atomic_database.family != "atomdb":
            raise ValueError("initial_ionization='cie' requires AtomDB atomic data.")
        if self.fractions is not None:
            unknown = sorted(set(self.fractions) - set(composition.element_symbols))
            if unknown:
                raise ValueError(f"Unknown element symbols in initial_ionization: {unknown}.")
        return resolve_initial_ion_fractions(
            mode=self.mode,
            elements=composition.elements,
            initial_ion_fractions=self.fractions,
            cie_kT_keV=self.cie_kt_keV,
            cie_atomdb_version=atomic_database.release if self.mode == "cie" else None,
        )

    def record(self) -> dict[str, object]:
        """Return the JSON-compatible record written to ``initial_state``."""
        if self.mode == "fractions":
            fractions = {
                str(symbol): np.asarray(values, dtype=np.float64).tolist()
                for symbol, values in (self.fractions or {}).items()
            }
            return {"initial_ionization": fractions}
        record: dict[str, object] = {"initial_ionization": self.mode}
        if self.mode == "cie":
            record["initial_cie_kt_keV"] = self.cie_kt_keV
        return record


__all__ = [
    "Array1D",
    "InitialIonization",
    "InitialIonizationMode",
    "resolve_initial_ion_fractions",
]
