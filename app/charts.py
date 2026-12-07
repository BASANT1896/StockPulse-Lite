"""Tiny server-side SVG bar chart, so the dashboard needs no JavaScript chart library."""
from __future__ import annotations

import math

from markupsafe import Markup, escape


def _nice(x: float) -> float:
    if x <= 0:
        return 1
    mag = 10 ** math.floor(math.log10(x))
    for m in (1, 2, 2.5, 5, 10):
        if x <= m * mag:
            return m * mag
    return 10 * mag


def grouped_bars(labels, series, w: int = 760, h: int = 250) -> Markup:
    """series = [(name, values, css_class), ...] -> inline SVG."""
    L, R, T, B = 44, 8, 10, 30
    iw, ih = w - L - R, h - T - B
    n = max(len(labels), 1)
    top = _nice(max([max(v) for _, v, _ in series if v] + [1]))
    cw = iw / n
    k = len(series)
    bw = cw * 0.76 / k
    p = [f'<svg viewBox="0 0 {w} {h}" class="chart" role="img" aria-label="Units sold and received">']
    for i in range(5):
        y = T + ih * i / 4
        p.append(f'<line x1="{L}" x2="{w - R}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/>')
        p.append(f'<text x="{L - 6}" y="{y + 4:.1f}" class="ax" text-anchor="end">{top * (4 - i) / 4:g}</text>')
    step = max(1, math.ceil(n / 10))
    for j, lab in enumerate(labels):
        x0 = L + j * cw + cw * 0.12
        for s, (name, vals, cls) in enumerate(series):
            v = vals[j]
            bh = ih * v / top
            p.append(f'<rect x="{x0 + s * bw:.1f}" y="{T + ih - bh:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
                     f'rx="1.5" class="bar {cls}"><title>{escape(lab)}: {escape(name)} {v}</title></rect>')
        if j % step == 0:
            p.append(f'<text x="{L + j * cw + cw / 2:.1f}" y="{h - 10}" class="ax" text-anchor="middle">{escape(lab)}</text>')
    p.append("</svg>")
    return Markup("".join(p))
