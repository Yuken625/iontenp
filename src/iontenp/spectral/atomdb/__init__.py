"""AtomDB-specific explicit-line emissivity API.

Lines are identified by AtomDB indices with :class:`AtomDBLineTransition`, and
:func:`synthesize_line_emissivity` evaluates one line of an evolution result at
one ionization age.  The remaining modules call PyAtomDB and are internal.
"""

from iontenp.spectral.atomdb.api import synthesize_line_emissivity
from iontenp.spectral.lines import AtomDBLineTransition, SnapshotLineEmissivity

__all__ = [
    "AtomDBLineTransition",
    "SnapshotLineEmissivity",
    "synthesize_line_emissivity",
]
