"""Training and validation loss for the BBA baseline against the Fourier-layer run.

Emits docs/figures/training_loss_fno.svg. Two panels rather than one with two
y-scales: a dual-axis chart invites the reader to compare two unrelated
quantities by where the lines happen to cross.

    python examples/plot_training_loss.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

RUNS = (("baseline", "runs/bba_1fme_fixed", "#2a78d6"), ("with FNO", "runs/bba_1fme_fno", "#eb6834"))
OUT = Path("docs/figures/training_loss_fno.svg")

W, H = 1000, 530
INK, INK2, INK3 = "#0b0b0b", "#52514e", "#8a8a85"
GRID, SURFACE = "#e9e9e6", "#fcfcfb"


def load(run: str) -> dict:
    rows = json.loads(Path(run, "history.json").read_text())
    tr = [r for r in rows if "loss" in r]
    va = [r for r in rows if "val_loss" in r]
    return {
        "step": np.array([r["step"] for r in tr], float),
        "loss": np.array([r["loss"] for r in tr], float),
        "vstep": np.array([r["step"] for r in va], float),
        "vloss": np.array([r["val_loss"] for r in va], float),
    }


class Panel:
    """A linear-x / (optionally log) -y plot area, in SVG user units."""

    def __init__(self, x0, y0, x1, y1, xlim, ylim, logy=False):
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1
        self.xlim, self.ylim, self.logy = xlim, ylim, logy

    def sx(self, v):
        a, b = self.xlim
        return self.x0 + (v - a) / (b - a) * (self.x1 - self.x0)

    def sy(self, v):
        a, b = self.ylim
        if self.logy:
            a, b, v = np.log10(a), np.log10(b), np.log10(np.maximum(v, 1e-12))
        return self.y1 - (v - a) / (b - a) * (self.y1 - self.y0)

    def path(self, xs, ys):
        pts = " ".join(f"{self.sx(x):.2f},{self.sy(y):.2f}" for x, y in zip(xs, ys))
        return f'<polyline points="{pts}" fill="none" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"'


def frame(p, xticks, yticks, yfmt, xlabel, ylabel, title, sub):
    s = [f'<text x="{p.x0}" y="{p.y0 - 34}" font-size="14" font-weight="700" fill="{INK}">{title}</text>',
         f'<text x="{p.x0}" y="{p.y0 - 16}" font-size="11.5" fill="{INK2}">{sub}</text>']
    for v in yticks:
        y = p.sy(v)
        s.append(f'<line x1="{p.x0}" y1="{y:.1f}" x2="{p.x1}" y2="{y:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'<text x="{p.x0 - 9}" y="{y + 4:.1f}" font-size="11" text-anchor="end" fill="{INK2}">{yfmt(v)}</text>')
    for v in xticks:
        x = p.sx(v)
        s.append(f'<text x="{x:.1f}" y="{p.y1 + 18}" font-size="11" text-anchor="middle" fill="{INK2}">'
                 f'{"0" if v == 0 else f"{v / 1000:g}k"}</text>')
    s.append(f'<line x1="{p.x0}" y1="{p.y1}" x2="{p.x1}" y2="{p.y1}" stroke="#c9c9c4" stroke-width="1"/>')
    s.append(f'<text x="{(p.x0 + p.x1) / 2:.0f}" y="{p.y1 + 40}" font-size="11.5" text-anchor="middle" fill="{INK3}">{xlabel}</text>')
    s.append(f'<text x="{p.x0 - 46}" y="{(p.y0 + p.y1) / 2:.0f}" font-size="11.5" text-anchor="middle" fill="{INK2}" '
             f'transform="rotate(-90 {p.x0 - 46} {(p.y0 + p.y1) / 2:.0f})">{ylabel}</text>')
    return s


def main() -> None:
    data = {name: load(run) for name, run, _ in RUNS}
    colour = {name: c for name, _, c in RUNS}

    left = Panel(86, 108, 486, 372, (0, 20000), (0.12, 0.80), logy=True)
    right = Panel(600, 108, 940, 372, (0, 20000), (0.142, 0.242))

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
           f'font-family="-apple-system, BlinkMacSystemFont, \'Segoe UI\', Helvetica, Arial, sans-serif">',
           f'<rect width="{W}" height="{H}" fill="{SURFACE}"/>',
           f'<text x="86" y="34" font-size="17" font-weight="700" fill="{INK}">'
           f'The Fourier layer trains 0.9% lower, and no sampled metric moves</text>',
           f'<text x="86" y="56" font-size="12.5" fill="{INK2}">'
           f'Identical configs but for three FNO flags; same warm start, 20,000 steps, batch 32. '
           f'The gap is small but systematic, not noise.</text>']

    out += frame(left, [0, 5000, 10000, 15000, 20000], [0.15, 0.2, 0.3, 0.4, 0.6, 0.8],
                 lambda v: f"{v:g}", "training step", "total loss (log scale)",
                 "Training loss", "logged every 50 steps")
    out += frame(right, [0, 5000, 10000, 15000, 20000], [0.15, 0.18, 0.21, 0.24],
                 lambda v: f"{v:.2f}", "training step", "validation loss",
                 "Validation loss", "held-out windows, every 2,000 steps")

    for name in data:
        d, c = data[name], colour[name]
        out.append(left.path(d["step"], d["loss"]) + f' stroke="{c}" opacity="0.92"/>')
        out.append(right.path(d["vstep"], d["vloss"]) + f' stroke="{c}"/>')
        for x, y in zip(d["vstep"], d["vloss"]):
            out.append(f'<circle cx="{right.sx(x):.1f}" cy="{right.sy(y):.1f}" r="4" fill="{c}" '
                       f'stroke="{SURFACE}" stroke-width="1.5"/>')

    # direct labels at the right edge of each panel, nudged apart
    for name, dy in (("baseline", -9), ("with FNO", 11)):
        d, c = data[name], colour[name]
        out.append(f'<text x="{left.x1 + 8}" y="{left.sy(d["loss"][-1]) + dy:.1f}" font-size="11.5" '
                   f'font-weight="600" fill="{c}">{name}</text>')
    for name in data:
        d, c = data[name], colour[name]
        dy = -11 if name == "baseline" else 15
        out.append(f'<text x="{right.sx(d["vstep"][-1]) - 6:.1f}" y="{right.sy(d["vloss"][-1]) + dy:.1f}" '
                   f'font-size="11.5" font-weight="600" text-anchor="end" fill="{c}">'
                   f'{name} {d["vloss"][-1]:.4f}</text>')

    # legend, because identity must never rest on colour alone
    lx, ly = 86, 462
    for i, (name, _, c) in enumerate(RUNS):
        x = lx + i * 132
        out.append(f'<line x1="{x}" y1="{ly - 4}" x2="{x + 20}" y2="{ly - 4}" stroke="{c}" stroke-width="2"/>')
        out.append(f'<text x="{x + 26}" y="{ly}" font-size="11.5" fill="{INK2}">{name}</text>')

    base, fno = data["baseline"], data["with FNO"]
    late = (fno["loss"] - base["loss"])[base["step"] > 10000]
    out.append(f'<text x="{lx}" y="{ly + 26}" font-size="11.5" fill="{INK3}">'
               f'last half: FNO lower by {abs(late.mean()):.4f} +- {late.std():.4f} '
               f'({100 * abs(late.mean()) / base["loss"][base["step"] > 10000].mean():.1f}%) '
               f'&#183; final val 0.1502 vs 0.1488</text>')
    out.append("</svg>")

    OUT.write_text("\n".join(out))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
