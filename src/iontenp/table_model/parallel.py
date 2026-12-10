"""Process-parallel table-model build: an evolution stage feeding a spectrum stage.

The parent submits the ``(v_shock, beta)`` pairs to ``N`` evolution workers.
Each finished :class:`~iontenp.core.EvolutionResult` comes back to the parent,
which passes it to one of ``M`` spectrum workers; their records are put back in
grid order before they are yielded.  Both stages run at the same time on
different pairs, so while a spectrum worker synthesizes pair ``k`` the
evolution workers solve the following pairs.

Why processes and this split:

- pyatomdb keeps global state (the active AtomDB release, session data), so
  threads are not safe; separate processes are.
- A pyatomdb session costs about 0.9 GB and 0.4 s (Z = 1-30), so only the
  spectrum workers hold one, reused for every pair they receive.
- The joined rate grids that every evolution reads (about 140 MiB for
  Z = 1-30) are written once as uncompressed ``.npy`` files and opened
  read-only with ``mmap`` by every evolution worker, so the operating system
  keeps one copy in its page cache.

The records come in the order of the serial build, from the same builder
methods.  BLAS is limited to one thread in the workers, so they equal a serial
build bit for bit only when that build also runs BLAS on one thread; the serial
build leaves the threads of the calling process unchanged, so with more threads
it differs by solver roundoff.  Any failure stops the build and is raised with the pair it belongs to;
nothing is written, because the parent writes the tables after the last
record.
"""

from __future__ import annotations

import atexit
import multiprocessing
import os
import shutil
import tempfile
import warnings
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Iterator

import numpy as np

from iontenp.table_model.parallel_settings import ParallelWorkers

if TYPE_CHECKING:
    from iontenp.table_model.builder import TableModelBuilder

#: Environment variables that limit BLAS/OpenMP threads in the workers.
_ONE_THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}

#: Approximate resident memory of one worker (Z = 1-30, AtomDB 3.1.3), used
#: only for the warning when the requested workers exceed physical memory.
SPECTRUM_WORKER_GIB = 1.6
EVOLUTION_WORKER_GIB = 1.0


class _WorkerState:
    builder: "TableModelBuilder | None" = None
    contexts: dict = {}
    stack: ExitStack | None = None
    installed_rates: str | None = None


_STATE = _WorkerState()


# --------------------------------------------------------------------------
# Worker side (module-level functions so that ``spawn`` can pickle them)
# --------------------------------------------------------------------------


def _init_worker(builder: "TableModelBuilder") -> None:
    _STATE.builder = builder
    _STATE.contexts = {}
    _STATE.stack = ExitStack()
    atexit.register(_STATE.stack.close)


def _export_joined_rates(directory: str) -> dict | None:
    """Write the joined rate grids of this build once and open them as memory maps."""
    from iontenp.evolution.atomic_data import load_evolution_atomic_data
    from iontenp.evolution.charge_state_rates import shared_rate_provider
    from iontenp.evolution.electron_energy_losses import atomic_data_needs

    builder = _STATE.builder
    _, database = builder._resolved_plasma_setup
    if database.family != "atomdb":
        return None
    physics = builder.physics
    data = load_evolution_atomic_data(
        database.release,
        family=database.family,
        **atomic_data_needs(physics.electron_energy_losses).load_arguments(),
    )
    provider = shared_rate_provider(
        data.charge_state_rate_table, multiple_ionization=physics.multiple_ionization
    )
    symbols = tuple(builder.composition.element_symbols)
    rates = provider.concatenated_rates(symbols)
    root = Path(directory)
    np.save(root / "values.npy", np.asarray(rates.values), allow_pickle=False)
    np.save(root / "steps.npy", np.asarray(rates.steps), allow_pickle=False)
    descriptor = {
        "key": provider.preloaded_key(symbols),
        "directory": str(root),
        "interpolation": rates.interpolation,
        "log_unavailable_element": rates.log_unavailable_element,
    }
    _install_joined_rates(descriptor)
    return descriptor


def _install_joined_rates(descriptor: dict | None) -> None:
    """Register the memory-mapped joined rates once per worker process."""
    if descriptor is None or _STATE.installed_rates == descriptor["directory"]:
        return
    from iontenp.evolution.charge_state_rates import (
        ConcatenatedChargeStateRates,
        install_preloaded_concatenated_rates,
    )

    root = Path(descriptor["directory"])
    key = tuple(descriptor["key"])
    key = (key[0], key[1], key[2], tuple(key[3]))
    rates = ConcatenatedChargeStateRates(
        element_symbols=key[3],
        interpolation=descriptor["interpolation"],
        values=np.load(root / "values.npy", mmap_mode="r", allow_pickle=False),
        steps=np.load(root / "steps.npy", mmap_mode="r", allow_pickle=False),
        log_unavailable_element=descriptor["log_unavailable_element"],
    )
    install_preloaded_concatenated_rates(key, rates)
    _STATE.installed_rates = descriptor["directory"]


def _evolve_task(index: int, v_shock: float, beta: float, rates: dict | None):
    _install_joined_rates(rates)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _STATE.builder._evolve_pair(v_shock=v_shock, beta=beta)
    return index, result, [(w.category, str(w.message)) for w in caught]


def _spectrum_task(index: int, v_shock: float, beta: float, result):
    builder = _STATE.builder
    context = builder._context_for(result, contexts=_STATE.contexts, stack=_STATE.stack)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        records = list(
            builder._pair_records(result=result, v_shock=v_shock, beta=beta, context=context)
        )
    return index, records, [(w.category, str(w.message)) for w in caught]


# --------------------------------------------------------------------------
# Parent side
# --------------------------------------------------------------------------


@contextmanager
def _one_blas_thread_for_children() -> Iterator[None]:
    """Set the one-thread variables while workers are spawned (they inherit them)."""
    saved = {name: os.environ.get(name) for name in _ONE_THREAD_ENV}
    os.environ.update(_ONE_THREAD_ENV)
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _warn_if_memory_is_short(workers: ParallelWorkers) -> None:
    try:
        physical = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        return
    need = (
        workers.spectra * SPECTRUM_WORKER_GIB + workers.evolution * EVOLUTION_WORKER_GIB
    ) * 2**30
    if need > physical:
        warnings.warn(
            f"{workers.evolution} evolution and {workers.spectra} spectrum workers need about "
            f"{need / 2**30:.1f} GiB (Z = 1-30), more than the {physical / 2**30:.1f} GiB of "
            "physical memory; use fewer workers.",
            RuntimeWarning,
            stacklevel=4,
        )


def _replay(caught) -> None:
    for category, message in caught:
        warnings.warn(message, category, stacklevel=4)


def iter_parallel_pair_records(
    builder: "TableModelBuilder",
    workers: ParallelWorkers,
    *,
    exposures: list,
) -> Iterator[list]:
    """Yield the records of each ``(v_shock, beta)`` pair, in grid order.

    ``exposures`` receives ``(index, v_shock, beta, extrapolated_rates)`` as in
    the serial build.
    """
    if builder.physics.atomic_data_selection.family != "atomdb":
        raise NotImplementedError(
            "Parallel table builds are implemented for AtomDB atomic data only; "
            "use workers=None for SPEX."
        )
    _warn_if_memory_is_short(workers)
    pairs = builder._grid_pairs()
    context = multiprocessing.get_context("spawn")
    rate_dir = tempfile.mkdtemp(prefix="iontenp-rates-")
    pending: dict[Future, tuple[str, int]] = {}
    try:
        with (
            _one_blas_thread_for_children(),
            ProcessPoolExecutor(
                max_workers=workers.evolution,
                mp_context=context,
                initializer=_init_worker,
                initargs=(builder,),
            ) as evolution_pool,
            ProcessPoolExecutor(
                max_workers=workers.spectra,
                mp_context=context,
                initializer=_init_worker,
                initargs=(builder,),
            ) as spectrum_pool,
        ):
            try:
                rates = evolution_pool.submit(_export_joined_rates, rate_dir).result()
                yield from _run_pipeline(
                    pairs, workers, evolution_pool, spectrum_pool, rates, pending, exposures
                )
            except BaseException:
                for future in pending:
                    future.cancel()
                evolution_pool.shutdown(wait=True, cancel_futures=True)
                spectrum_pool.shutdown(wait=True, cancel_futures=True)
                raise
    finally:
        shutil.rmtree(rate_dir, ignore_errors=True)


def _run_pipeline(pairs, workers, evolution_pool, spectrum_pool, rates, pending, exposures):
    # Keep at most this many evolution results waiting for or in the spectrum
    # stage, so finished results (about 9 MiB each for Z = 1-30) cannot pile up.
    max_backlog = workers.evolution + 2 * workers.spectra
    next_submit = 0
    next_yield = 0
    finished: dict[int, list] = {}
    while next_yield < len(pairs):
        n_evolving = sum(1 for kind, _ in pending.values() if kind == "evolution")
        while (
            next_submit < len(pairs)
            and n_evolving < workers.evolution
            and len(pending) < max_backlog
        ):
            v_shock, beta = pairs[next_submit]
            future = evolution_pool.submit(_evolve_task, next_submit, v_shock, beta, rates)
            pending[future] = ("evolution", next_submit)
            next_submit += 1
            n_evolving += 1
        done, _ = wait(list(pending), return_when=FIRST_COMPLETED)
        for future in done:
            kind, index = pending.pop(future)
            v_shock, beta = pairs[index]
            try:
                _, payload, caught = future.result()
            except BaseException as exc:
                exc.add_note(
                    f"iontenp table row failed in {kind} at v_shock={v_shock}, beta={beta}."
                )
                raise
            _replay(caught)
            if kind == "evolution":
                _record_exposure(exposures, index, v_shock, beta, payload)
                spectrum = spectrum_pool.submit(_spectrum_task, index, v_shock, beta, payload)
                pending[spectrum] = ("spectra", index)
            else:
                finished[index] = payload
        while next_yield in finished:
            yield finished.pop(next_yield)
            next_yield += 1


def _record_exposure(exposures, index, v_shock, beta, result) -> None:
    from iontenp.table_model.builder import TableModelBuilder

    TableModelBuilder._record_exposure(exposures, index, v_shock, beta, result)


__all__ = ["ParallelWorkers", "iter_parallel_pair_records"]
