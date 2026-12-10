"""Evaluate the standard AtomDB IR fits, retaining all electron-ionization edges."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np

from iontenp.atomic_data.charge_state_rates import (
    DEFAULT_CHARGE_STATE_RATE_N_TEMPERATURE,
    _as_temperature_grid_K,
    _normalize_elements,
    default_charge_state_rate_temperature_grid_K,
)
from iontenp.atomic_data.charge_transitions import (
    ChargeTransitionRateTable,
    load_charge_transition_table,
)
from iontenp.atomic_data.ionization_potential import (
    IonizationPotentialTable,
    load_ionization_potential_table_npz,
)
from iontenp.atomic_data.registry import (
    activated_atomdb_version,
    atomic_data_version_dir,
    file_sha256,
    read_atomic_data_manifest,
    resolve_atomdb_root,
)
from iontenp.core import atomic_number


def extrapolated_intervals_K(grid_K, extrapolated, *, label):
    """Return ``[[T_start, T_end], ...]`` grid intervals where a rate is extrapolated.

    ``extrapolated`` marks grid points where AtomDB's ``extrap=False`` evaluation
    is not finite or differs from the ``extrap=True`` value used in the table.
    """
    mask = np.asarray(extrapolated, dtype=bool)
    if mask.shape != np.shape(grid_K):
        raise ValueError(f"Invalid extrapolation mask shape for {label}.")
    intervals, start = [], None
    for index, flag in enumerate(mask):
        if flag and start is None:
            start = index
        if start is not None and (not flag or index == mask.size - 1):
            end = index if flag else index - 1
            intervals.append([float(grid_K[start]), float(grid_K[end])])
            start = None
    return intervals


def _extrapolated(extrap_true, extrap_false):
    exact = np.asarray(extrap_false, dtype=float)
    return ~(np.isfinite(exact) & (exact == np.asarray(extrap_true, dtype=float)))


def _rows(ir, process, q, destination):
    data = ir[1].data
    # AtomDB stores one-based ion stages, including q+1 -> q recombination.
    return np.flatnonzero(
        (data["TR_TYPE"] == process)
        & (data["ION_INIT"] == q + 1)
        & (data["ION_FINAL"] == destination + 1)
    )


def _finite_component_rate(raw, *, negative_rate_policy):
    if negative_rate_policy not in {"raise", "roundoff_zero"}:
        raise ValueError("negative_rate_policy must be 'raise' or 'roundoff_zero'.")
    raw = np.asarray(raw, dtype=float)
    if np.any(~np.isfinite(raw)):
        raise ValueError("Nonfinite AtomDB component rate.")
    threshold = float(np.finfo(np.float64).eps * np.max(raw, initial=0.0))
    count = int(np.count_nonzero(raw < 0))
    change = float(-np.min(raw, initial=0.0))
    if count and (negative_rate_policy != "roundoff_zero" or change > threshold):
        raise ValueError("Negative AtomDB component exceeds the selected numerical policy.")
    return np.maximum(raw, 0.0), {
        "negative_count": count,
        "max_abs_change_cm3_s": change,
        "roundoff_threshold_cm3_s": threshold,
    }


def build_atomdb_charge_transition_table(
    *,
    atomdb_version: str,
    elements: Iterable[str],
    te_grid_K=None,
    n_temperature: int = DEFAULT_CHARGE_STATE_RATE_N_TEMPERATURE,
    metadata: Mapping[str, object] | None = None,
    negative_rate_policy: str = "roundoff_zero",
) -> ChargeTransitionRateTable:
    """Evaluate CI+EA, every stored multi-ionization CI edge, and adjacent RR+DR.

    Uses ``get_ionrec_rate(..., separate=True, multiion=True, extrap=True)`` on
    explicitly cached offline IR/LV files. No eigen data, CX, redistribution or
    EA correction is used. Temperatures are K; coefficients are cm^3/s. Missing
    required data and nonfinite rates fail. By default (``roundoff_zero``) a
    negative component value is set to zero only if its magnitude is at most
    float64 eps times the component maximum on the supplied grid; any larger
    negative value stops preparation. ``"raise"`` stops on any negative value.
    Each component's count of zeroed values, threshold, and largest change are
    recorded in ``metadata["component_inventory"]``. Missing process records are
    distinguished from evaluated zero by the same inventory.

    AtomDB is also evaluated with ``extrap=False``. Grid intervals where that
    evaluation is not finite or differs from the tabulated ``extrap=True`` value
    are recorded per edge and recombination column in
    ``metadata["extrapolated_rates"]``.
    """
    _finite_component_rate(np.array([0.0]), negative_rate_policy=negative_rate_policy)
    grid = (
        default_charge_state_rate_temperature_grid_K(n_temperature)
        if te_grid_K is None
        else _as_temperature_grid_K(te_grid_K)
    )
    symbols = _normalize_elements(elements)
    root = resolve_atomdb_root().resolve()
    filemap = root / f"filemap_v{atomdb_version}"
    settings = {"filemap": str(filemap), "atomdbroot": str(root)}
    source_hashes = {str(filemap.relative_to(root)): file_sha256(filemap)}
    level_inventory = {}
    srcs, dsts, ions, recs, inventory = {}, {}, {}, {}, {}
    extrapolated_rates = {}
    from pyatomdb import atomdb

    def opened(z, z1, dtype, cache, *, required=True):
        hdus = atomdb.get_data(z, z1, dtype, settings=settings, datacache=cache, offline=True)
        if hdus is False or hdus is None:
            mapped = atomdb.get_filemap_file(
                dtype, z, z1, fmapfile=str(filemap), atomdbroot=str(root), quiet=True
            )
            if required or mapped not in {"", b""}:
                raise FileNotFoundError(f"Missing AtomDB {dtype}: Z={z}, z1={z1}.")
            level_inventory[f"Z{z}_z1{z1}"] = "not_recorded_in_filemap"
            return False
        path = Path(hdus.filename()).resolve()
        source_hashes[str(path.relative_to(root))] = file_sha256(path)
        return hdus

    with activated_atomdb_version(atomdb_version, allow_download=False):
        for element in symbols:
            z = atomic_number(element)
            # Discard each element's cache after evaluation: large LV files are not
            # retained for all elements at once. Raw HDUs are explicitly closed.
            cache, handles = {}, []
            edges, recombination, records, components = {}, [], [], []
            edge_extrapolated, rec_extrapolated = {}, []
            try:
                for q in range(z):
                    ir = opened(z, q + 1, "IR", cache)
                    lv = opened(z, q + 1, "LV", cache, required=False)
                    lvp = opened(z, q + 2, "LV", cache, required=False)
                    handles.extend([ir, lv, lvp])
                    if int(ir[1].header["ELEMENT"]) != z or int(ir[1].header["ION_STAT"]) != q:
                        raise ValueError("IR header does not match requested charge state.")
                    ci, ea, rr, dr, multi = atomdb.get_ionrec_rate(
                        Te_in=grid,
                        Z=z,
                        z1=q + 1,
                        settings=settings,
                        datacache=cache,
                        Te_unit="K",
                        separate=True,
                        multiion=True,
                        extrap=True,
                    )
                    ci0, ea0, rr0, dr0, multi0 = atomdb.get_ionrec_rate(
                        Te_in=grid,
                        Z=z,
                        z1=q + 1,
                        settings=settings,
                        datacache=cache,
                        Te_unit="K",
                        separate=True,
                        multiion=True,
                        extrap=False,
                    )
                    exact = {"CI": ci0, "EA": ea0, "RR": rr0, "DR": dr0}
                    rec_parts, rec_mask = [], np.zeros(grid.shape, dtype=bool)
                    expected = set(
                        int(r) - q - 1
                        for r in ir[1].data["ION_FINAL"][
                            (ir[1].data["TR_TYPE"] == "CI") & (ir[1].data["ION_FINAL"] >= q + 3)
                        ]
                    )
                    if set(multi) != expected:
                        raise ValueError(
                            "Public multi-ionization output differs from IR inventory."
                        )
                    components = [
                        ("CI", q, q + 1, ci),
                        ("EA", q, q + 1, ea),
                        ("RR", q + 1, q, rr),
                        ("DR", q + 1, q, dr),
                    ]
                    for jump, rate in sorted(multi.items()):
                        components.append(("CI_multi", q, q + int(jump), rate))
                    for process, source, dest, rate in components:
                        reference = (
                            multi0.get(dest - source, np.full(grid.shape, np.nan))
                            if process == "CI_multi"
                            else exact[process]
                        )
                        extrapolated = _extrapolated(rate, reference)
                        indices = _rows(
                            ir, "CI" if process == "CI_multi" else process, source, dest
                        )
                        references = (
                            sorted(set(str(x).strip() for x in ir[1].data["RATE_REF"][indices]))
                            if "RATE_REF" in ir[1].data.names
                            else []
                        )
                        records.append(
                            {
                                "process": process,
                                "source_charge": source,
                                "destination_charge": dest,
                                "status": "recorded" if indices.size else "not_recorded",
                                "row_indices_0based": indices.tolist(),
                                "rate_reference": references,
                                "par_type": sorted(
                                    set(int(x) for x in ir[1].data["PAR_TYPE"][indices])
                                ),
                                "file": str(Path(ir.filename()).resolve().relative_to(root)),
                            }
                        )
                        array = np.asarray(rate, dtype=float)
                        if array.shape != grid.shape:
                            raise ValueError(f"Invalid rate shape: {element}, {source}->{dest}.")
                        corrected, correction = _finite_component_rate(
                            array, negative_rate_policy=negative_rate_policy
                        )
                        records[-1]["negative_rate_correction"] = correction
                        if process in {"CI", "EA", "CI_multi"}:
                            edges[source, dest] = edges.get((source, dest), 0.0) + corrected
                            edge_extrapolated[source, dest] = (
                                edge_extrapolated.get((source, dest), False) | extrapolated
                            )
                        else:
                            rec_parts.append(corrected)
                            rec_mask |= extrapolated
                    recombination.append(sum(rec_parts))
                    rec_extrapolated.append(rec_mask)
                ordered = sorted(edges)
                srcs[element] = np.array([a for a, b in ordered], dtype=np.int64)
                dsts[element] = np.array([b for a, b in ordered], dtype=np.int64)
                ions[element] = np.column_stack([edges[edge] for edge in ordered])
                recs[element] = np.column_stack(recombination)
                inventory[element] = records
                entries = [
                    {
                        "process": "ionization",
                        "source_charge": int(a),
                        "destination_charge": int(b),
                        "extrapolated_K": extrapolated_intervals_K(
                            grid, edge_extrapolated[a, b], label=f"{element} {a}->{b}"
                        ),
                    }
                    for a, b in ordered
                ] + [
                    {
                        "process": "recombination",
                        "source_charge": q + 1,
                        "destination_charge": q,
                        "extrapolated_K": extrapolated_intervals_K(
                            grid, mask, label=f"{element} {q + 1}->{q}"
                        ),
                    }
                    for q, mask in enumerate(rec_extrapolated)
                ]
                extrapolated_rates[element] = [e for e in entries if e["extrapolated_K"]]
            finally:
                for h in {id(h): h for h in handles if h is not False}.values():
                    h.close()
    provenance = dict(metadata or {})
    provenance.update(
        database={"family": "atomdb", "release": atomdb_version},
        atomdb_version=atomdb_version,
        multiple_ionization=True,
        pyatomdb_version=version("pyatomdb"),
        generation_conditions={
            "backend": "pyatomdb.atomdb.get_ionrec_rate",
            "separate": True,
            "multiion": True,
            "extrap": True,
            "Te_unit": "K",
            "rate_unit": "cm^3 s^-1",
            "offline": True,
            "filemap": filemap.name,
            "interpolation": "none",
            "recombination_index": "column q: q+1 -> q",
            "unrecorded_process_policy": "zero with explicit inventory status",
            "missing_file_policy": "raise if IR or filemap-listed LV missing",
            "unlisted_LV_policy": "standard get_ionrec_rate with cached False",
            "nan_policy": "raise",
            "negative_rate_policy": negative_rate_policy,
            "roundoff_criterion": "abs(negative) <= float64 eps * max(nonnegative component on supplied temperature grid)",
            "extrapolation_criterion": "extrap=False value is not finite or differs from extrap=True",
        },
        input_sha256=source_hashes,
        unlisted_level_files=level_inventory,
        generator_source_sha256=file_sha256(__file__),
        pyatomdb_source_sha256=file_sha256(atomdb.__file__)
        if hasattr(atomdb, "__file__")
        else None,
        python_version=sys.version,
        numpy_version=np.__version__,
        component_inventory=inventory,
        extrapolated_rates=extrapolated_rates,
    )
    return ChargeTransitionRateTable(grid, srcs, dsts, ions, recs, provenance)


@dataclass(frozen=True)
class AtomDBChargeTransitionBundle:
    """AtomDB full rates and physically separate ionization potentials."""

    charge_state_rate_table: ChargeTransitionRateTable
    ionization_potential_table: IonizationPotentialTable
    metadata: Mapping[str, object]

    def __post_init__(self):
        rates, potentials = self.charge_state_rate_table, self.ionization_potential_table
        if rates.database.family != "atomdb" or potentials.database != rates.database:
            raise ValueError("AtomDB bundle components must share an AtomDB database identity.")
        if set(rates.ionization_cm3_s) != set(potentials.ionization_potential_erg_by_element):
            raise ValueError("AtomDB bundle component elements must match.")


def load_atomdb_charge_transition_bundle(*, atomdb_version, data_dir=None):
    """Load the checked rate coefficients and ionization potentials of one release."""
    manifest = read_atomic_data_manifest(
        atomdb_version,
        data_dir=data_dir,
        require=("charge_state_rates", "ionization_potentials"),
    )
    folder = atomic_data_version_dir(atomdb_version, data_dir=data_dir)
    return AtomDBChargeTransitionBundle(
        load_charge_transition_table(folder / "charge_state_rates.npz"),
        load_ionization_potential_table_npz(folder / "ionization_potentials.npz"),
        {"manifest": manifest, "data_directory": str(folder)},
    )
