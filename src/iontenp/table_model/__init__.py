"""Snapshot XSPEC table-model generation.

The notebook-facing entry point is :func:`write_snapshot_table_model`.  The
grid, template, builder, and writer classes live in the submodules and are
internal.
"""

from iontenp.table_model.api import SnapshotTableModel, write_snapshot_table_model

__all__ = [
    "SnapshotTableModel",
    "write_snapshot_table_model",
]
