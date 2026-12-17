"""Print-size restyling for the paper's figures.

The study's plotting scripts draw large canvases (10-25 in wide) with large
fonts, and LaTeX then shrinks each one by a different factor, so the text in
the PDF ends up anywhere between 3 and 9 pt. This module redraws a finished
figure at the width it occupies on the page, so LaTeX includes it at scale
1 and every figure shares the same text sizes:

    tick labels                                     TICK_PT  (7 pt)
    axis labels, titles, legends, colour bars       LABEL_PT (8 pt)
    other text (annotations, panel notes)           clamped to [TICK_PT, LABEL_PT]

Line widths and marker sizes are scaled with the figure, with a floor so
nothing becomes a hairline. Page sizes are those of the Springer Nature
two-column template (sn-jnl.cls, option iicol): text block 160 mm, column
76 mm.

Use it through `paper_figures`, which intercepts `Figure.savefig` so the
plotting functions run unchanged:

    with paper_figures({"controls_fan.png": ("fig03_toy_controls.png", 0.8 * TEXT_WIDTH_IN)},
                       outdir="docs/paper_figures"):
        controls_fan()

Only the files named in the mapping are written (restyled, to `outdir`);
every other savefig call inside the block is skipped, so the scripts' own
full-size figures are left as they are.
"""
from __future__ import annotations

import contextlib
import os
from typing import Callable

import matplotlib.figure
from matplotlib.collections import Collection, PathCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

MM = 1 / 25.4
TEXT_WIDTH_IN = 160 * MM
COLUMN_WIDTH_IN = 76 * MM

TICK_PT = 7.0
LABEL_PT = 8.0
MIN_LINE_PT = 0.5
MIN_MARKER_PT = 2.0
DPI = 600


def _scale_line(ln: Line2D, s: float) -> None:
    if ln.get_linestyle() not in ("None", "none", "", " "):
        ln.set_linewidth(max(ln.get_linewidth() * s, MIN_LINE_PT))
    if ln.get_marker() not in (None, "None", "none", "", " "):
        ln.set_markersize(max(ln.get_markersize() * s, MIN_MARKER_PT))
        ln.set_markeredgewidth(ln.get_markeredgewidth() * s)


def _scale_collection(c: Collection, s: float) -> None:
    lws = c.get_linewidths()
    if len(lws):
        c.set_linewidths([lw * s if lw == 0 else max(lw * s, MIN_LINE_PT * 0.6) for lw in lws])
    if isinstance(c, PathCollection):
        sizes = c.get_sizes()
        if len(sizes):
            c.set_sizes([max(sz * s * s, MIN_MARKER_PT ** 2) for sz in sizes])


def _scale_patch(p: Patch, s: float) -> None:
    lw = p.get_linewidth()
    if lw:
        p.set_linewidth(max(lw * s, MIN_LINE_PT * 0.6))


def _other_text_pt(t, s: float) -> float:
    return min(max(round(t.get_fontsize() * s * 2) / 2, TICK_PT), LABEL_PT)


def restyle(fig: matplotlib.figure.Figure, width_in: float, *, height_in: float | None = None,
            relayout: bool | Callable = True) -> None:
    """Resize `fig` to `width_in` and set every artist to print size.

    `height_in` defaults to the original aspect ratio. `relayout=True` re-runs
    tight_layout (needed because the text no longer shrinks with the
    figure); pass False to keep a hand-placed layout, or a callable
    `f(fig)` to lay the figure out yourself.
    """
    w, h = fig.get_size_inches()
    s = width_in / w
    fig.set_size_inches(width_in, height_in if height_in else h * s)

    texts_done: set[int] = set()

    def set_text(t, pt):
        if t is not None and id(t) not in texts_done:
            t.set_fontsize(pt)
            texts_done.add(id(t))

    for ax in fig.axes:
        for ln in ax.lines:
            _scale_line(ln, s)
        for c in ax.collections:
            _scale_collection(c, s)
        for p in ax.patches:
            _scale_patch(p, s)
        for t in ax.get_xticklabels(which="both") + ax.get_yticklabels(which="both"):
            set_text(t, TICK_PT)
        ax.xaxis.get_offset_text().set_fontsize(TICK_PT)
        ax.yaxis.get_offset_text().set_fontsize(TICK_PT)
        for axis in (ax.xaxis, ax.yaxis):
            # Shrink ticks to print size, but leave hidden ones hidden.
            ticks = axis.get_major_ticks()
            if ticks and ticks[0].tick1line.get_markersize() > 0:
                axis.set_tick_params(which="major", length=2.5, width=0.5, pad=2)
                axis.set_tick_params(which="minor", length=1.5, width=0.4)
            else:
                axis.set_tick_params(which="both", pad=2)
        for sp in ax.spines.values():
            sp.set_linewidth(0.6)
        for t in (ax.xaxis.label, ax.yaxis.label, ax.title, ax._left_title, ax._right_title):
            set_text(t, LABEL_PT)
        ax.xaxis.labelpad = min(ax.xaxis.labelpad, 3)
        ax.yaxis.labelpad = min(ax.yaxis.labelpad, 3)
        leg = ax.get_legend()
        if leg is not None:
            _restyle_legend(leg, s, set_text)
        for t in ax.texts:
            set_text(t, _other_text_pt(t, s))

    for leg in list(fig.legends):
        _restyle_legend(leg, s, set_text)
    if fig._suptitle is not None:
        set_text(fig._suptitle, LABEL_PT)
    for t in fig.texts:
        set_text(t, _other_text_pt(t, s))
    for ln in fig.lines:
        _scale_line(ln, s)
    for p in fig.patches:
        _scale_patch(p, s)

    if callable(relayout):
        relayout(fig)
    elif relayout:
        fig.tight_layout(pad=0.3)


def _restyle_legend(leg, s, set_text) -> None:
    """Legend at print size.

    A legend fixes its spacing in pixels when it is created, so resizing its
    text afterwards leaves the old, large gaps. A legend from a figure that
    was shrunk is therefore built again, from its own handles, at print size.
    """
    for hdl in leg.legend_handles:
        if isinstance(hdl, Line2D):
            _scale_line(hdl, s)
        elif isinstance(hdl, Collection):
            _scale_collection(hdl, s)
        elif isinstance(hdl, Patch):
            _scale_patch(hdl, s)
    if s > 0.9:  # drawn near print size already: keep it as it is
        for t in leg.get_texts():
            set_text(t, LABEL_PT)
        set_text(leg.get_title(), LABEL_PT)
        leg.get_frame().set_linewidth(0.5)
        return

    parent = leg.parent
    title = leg.get_title().get_text()
    kw = dict(loc=leg._loc, ncols=leg._ncols, frameon=leg.get_frame_on(),
              fontsize=LABEL_PT, title=title or None, title_fontsize=LABEL_PT,
              handlelength=min(leg.handlelength, 1.6), handletextpad=min(leg.handletextpad, 0.5),
              borderpad=min(leg.borderpad, 0.3), labelspacing=min(leg.labelspacing, 0.3),
              columnspacing=min(leg.columnspacing, 1.0), borderaxespad=min(leg.borderaxespad, 0.3),
              markerscale=leg.markerscale, numpoints=leg.numpoints, scatterpoints=leg.scatterpoints)
    if leg._bbox_to_anchor is not None:
        kw["bbox_to_anchor"] = leg._bbox_to_anchor
    handles = list(leg.legend_handles)
    labels = [t.get_text() for t in leg.get_texts()]
    leg.remove()
    new = parent.legend(handles, labels, **kw)
    new.get_frame().set_linewidth(0.5)
    for t in new.get_texts():
        set_text(t, LABEL_PT)


@contextlib.contextmanager
def paper_figures(mapping: dict, outdir: str):
    """Within the block, `savefig` to a basename in `mapping` writes the
    restyled figure to `outdir` instead; any other `savefig` is skipped.

    mapping: {source basename: (paper filename, width_in)} or
             {source basename: (paper filename, width_in, restyle kwargs)}
    """
    os.makedirs(outdir, exist_ok=True)
    original = matplotlib.figure.Figure.savefig

    def savefig(fig, fname, *args, **kwargs):
        base = os.path.basename(str(fname))
        if base not in mapping:
            return None
        name, width, *rest = mapping[base]
        restyle(fig, width, **(rest[0] if rest else {}))
        path = os.path.join(outdir, name)
        original(fig, path, dpi=DPI)
        print(f"wrote {path}")
        return None

    matplotlib.figure.Figure.savefig = savefig
    try:
        yield
    finally:
        matplotlib.figure.Figure.savefig = original
