"""Worker counts of a parallel table-model build."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class ParallelWorkers:
    """Numbers of evolution and spectrum worker processes.

    Evolution workers solve one ``(v_shock, beta)`` evolution at a time and
    hold no spectral session.  Spectrum workers each keep one pyatomdb session
    per AtomDB release (about 0.9 GB for Z = 1-30) and synthesize every
    tabulated ``tau`` of the evolutions they receive.
    """

    evolution: int
    spectra: int = 1

    def __post_init__(self) -> None:
        for name in ("evolution", "spectra"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"workers[{name!r}] must be a positive integer, not {value!r}.")


def parallel_workers_from_argument(
    workers: int | Mapping[str, int] | None,
) -> ParallelWorkers | None:
    """Translate the public ``workers`` argument.

    ``None`` keeps the serial build, an integer gives that many evolution
    workers and one spectrum worker, and ``{"evolution": N, "spectra": M}``
    sets both (``"spectra"`` defaults to 1).
    """
    if workers is None:
        return None
    if isinstance(workers, Mapping):
        unknown = set(workers) - {"evolution", "spectra"}
        if unknown:
            raise ValueError(f"Unknown workers keys: {sorted(unknown)!r}.")
        if "evolution" not in workers:
            raise ValueError("workers must give the number of 'evolution' workers.")
        return ParallelWorkers(evolution=workers["evolution"], spectra=workers.get("spectra", 1))
    if isinstance(workers, bool) or not isinstance(workers, int):
        raise TypeError("workers must be None, a positive integer, or a mapping.")
    return ParallelWorkers(evolution=workers)


__all__ = ["ParallelWorkers", "parallel_workers_from_argument"]
