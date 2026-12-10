"""Fixed figure style shared by the iontenp plotting functions.

Every figure is drawn under one complete style on top of Matplotlib's
defaults, so the user's matplotlibrc and session rcParams do not change it.
"""

from __future__ import annotations

from typing import Literal

import numpy as np

# Figure layout of every iontenp figure, sized for an AAS journal (AASTeX v7.0.1,
# ``twocolumn``) page so that the figure is included at 1:1 scale with
# ``\includegraphics[width=\columnwidth]``. Measured from aastex701.cls:
# \columnwidth = 242.26653 pt, \textwidth = 513.11743 pt, \textheight = 657.3189 pt,
# body text 10 pt, captions 9 pt.
_TEX_PT_PER_IN = 72.27
FigureWidth = Literal["column", "page"]
_FIGURE_WIDTH_IN = {
    "column": 242.26653 / _TEX_PT_PER_IN,
    "page": 513.11743 / _TEX_PT_PER_IN,
}
_MAX_FIGURE_HEIGHT_IN = 8.5  # \textheight (9.10 in) less room for the caption
# All figure text is larger than the 10 pt body text.
_FONT_SIZE_PT = 11.0
_LABEL_SIZE_PT = 12.0
# Concrete family bundled with Matplotlib (Times-like, as in AAS typesetting).
# Generic names such as "serif" are resolved against the rcParams in force at
# draw time, so they would let the user's matplotlibrc into the figure.
_FONT_FAMILY = "STIXGeneral"
_MAX_LABELLED_DECADES = 4.5
_LEGEND_COLUMNS = 4  # most legend columns in a one-column figure
_LEGEND_KW = {
    "frameon": False,
    "fontsize": _FONT_SIZE_PT,
    "handlelength": 1.4,
    "handletextpad": 0.4,
    "borderpad": 0.0,
    "borderaxespad": 0.0,
    "labelspacing": 0.25,
}
_LEGEND_Y = 1.025  # bottom of the legend, in axes coordinates
_LEGEND_MIN_GAP = 0.03  # smallest gap between legend columns, in axes widths
# Complete style applied on top of Matplotlib's defaults, so that neither a
# matplotlibrc nor rcParams changed at run time alter the figure.
_STYLE = {
    "font.family": [_FONT_FAMILY],
    "mathtext.fontset": "stix",
    "font.size": _FONT_SIZE_PT,
    "axes.labelsize": _LABEL_SIZE_PT,
    "legend.fontsize": _FONT_SIZE_PT,
    "xtick.labelsize": _FONT_SIZE_PT,
    "ytick.labelsize": _FONT_SIZE_PT,
    "figure.dpi": 100,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.minor.width": 0.6,
    "ytick.minor.width": 0.6,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "xtick.minor.size": 2.0,
    "ytick.minor.size": 2.0,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
}


def _set_decade_ticks(axis) -> None:
    """Label at most about 4.5 decades; mark the remaining decades unlabelled."""
    from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter

    lower, upper = axis.get_view_interval()
    lo = int(np.floor(np.log10(lower)))
    hi = int(np.ceil(np.log10(upper)))
    step = max(1, int(np.ceil((hi - lo) / _MAX_LABELLED_DECADES)))
    decades = range(lo, hi + 1)
    axis.set_major_locator(FixedLocator([10.0**k for k in decades if k % step == 0]))
    if step > 1:
        axis.set_minor_locator(FixedLocator([10.0**k for k in decades]))
    else:
        axis.set_minor_locator(LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=100))
    axis.set_minor_formatter(NullFormatter())


def _place_legend_across_axes(fig, ax, handles=None, labels=None):
    """Put the legend above the axes on columns spanning the axes width.

    A one-column figure allows four legend columns and a wider figure
    proportionally more (eight at page width). The legend uses as many
    columns as it has entries, at least four and at most that limit, and
    fewer (at least two) when they would be wider than the axes. Entries read
    row by row. The first column starts on
    the left edge of the axes and the text of the last column ends on its
    right edge, with equal gaps between columns. ``handles`` and ``labels``
    replace the entries of the axes when given. Return the number of rows and
    one column legend.
    """
    if handles is None:
        handles, labels = ax.get_legend_handles_labels()
    handles, labels = list(handles), list(labels)
    width_ratio = fig.get_size_inches()[0] / _FIGURE_WIDTH_IN["column"]
    limit = max(_LEGEND_COLUMNS, int(np.floor(_LEGEND_COLUMNS * width_ratio + 1e-9)))
    start = min(limit, max(len(handles), _LEGEND_COLUMNS))
    for columns in range(start, 1, -1):
        rows, legends, widths = _legend_columns(fig, ax, handles, labels, columns)
        if sum(widths) + _LEGEND_MIN_GAP * (columns - 1) <= 1.0 or columns == 2:
            break
        for legend in legends:
            legend.remove()
    gap = max(0.0, (1.0 - sum(widths)) / (columns - 1))
    x = 0.0
    for legend, width in zip(legends, widths, strict=True):
        legend.set_bbox_to_anchor((x, _LEGEND_Y), transform=ax.transAxes)
        x += width + gap
    return rows, legends[0]


def _legend_columns(fig, ax, handles, labels, columns):
    """Draw one legend per column; return rows, legends and widths in axes units."""
    from matplotlib.lines import Line2D

    handles, labels = list(handles), list(labels)
    # Fewer entries than columns: fill the grid with invisible entries so the
    # spacing matches a full row.
    while len(handles) < columns:
        handles.append(Line2D([], [], linestyle="none"))
        labels.append("")
    rows = -(-len(handles) // columns)
    legends = []
    for column in range(columns):
        index = list(range(column, len(handles), columns))
        padding = rows - len(index)
        # Pad short columns so that the rows line up across columns.
        legend = ax.legend(
            [handles[i] for i in index] + [Line2D([], [], linestyle="none")] * padding,
            [labels[i] for i in index] + [""] * padding,
            ncols=1,
            loc="lower left",
            bbox_to_anchor=(0.0, _LEGEND_Y),
            **_LEGEND_KW,
        )
        legends.append(legend)
    # ax.legend keeps only the latest legend; register the others as artists.
    for legend in legends[:-1]:
        ax.add_artist(legend)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    axes_width = ax.get_window_extent(renderer).width
    widths = [legend.get_window_extent(renderer).width / axes_width for legend in legends]
    return rows, legends, widths


def _fix_tick_fonts(fig) -> None:
    """Store tick-label fonts on each axis so later ticks ignore global rcParams."""
    import matplotlib

    kwargs = {"labelsize": _FONT_SIZE_PT}
    if tuple(int(v) for v in matplotlib.__version__.split(".")[:2]) >= (3, 8):
        kwargs["labelfontfamily"] = _FONT_FAMILY
    for ax in fig.axes:
        ax.tick_params(which="both", **kwargs)


def _render(draw):
    """Call ``draw()`` under the fixed style and return its finished figure."""
    import matplotlib
    import matplotlib.pyplot as plt

    with plt.style.context(["default", _STYLE]):
        fig = draw()
        _fix_tick_fonts(fig)
        fig.canvas.draw()
        # The first figure of a session loads the pyplot backend, and the
        # notebook inline backend then turns interactive mode on. The context
        # restores every rcParam on exit, which would turn it off again and
        # stop later figures from being displayed. The style never sets
        # interactive, so a change here comes only from the backend.
        interactive = matplotlib.is_interactive()
    matplotlib.interactive(interactive)
    _display_once(fig)
    return fig


def _display_once(fig) -> None:
    """Let IPython show ``fig`` once per cell, whether returned or assigned.

    The figure stays registered with pyplot, so the notebook backend shows it
    at the end of the cell also when it is assigned (``fig = plot_...``). A bare
    call would otherwise be shown twice: as the cell's result and again by that
    end-of-cell display. Whichever display comes first releases the figure from
    pyplot, so the second finds nothing to show; displaying ``fig`` later draws
    it as usual.
    """

    def _ipython_display_() -> None:
        import matplotlib.pyplot as plt
        from IPython.display import display

        plt.close(fig)
        del fig._ipython_display_
        try:
            display(fig)
        finally:
            fig._ipython_display_ = _ipython_display_

    fig._ipython_display_ = _ipython_display_
