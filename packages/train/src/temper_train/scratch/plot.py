"""Both loss curves on one axis, and their difference below it, as a plain SVG file."""

import math
from collections.abc import Sequence
from html import escape
from typing import Any

SURFACE, INK, MUTED, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE = "#257de0", "#f47230"
WIDTH, LEFT, RIGHT = 880, 72, 24
PANELS = ((116, 260), (440, 110))  # top and height: losses, then the difference


def _ticks(low: float, high: float, count: int = 4) -> list[float]:
    """Round numbers that cover the range."""
    span = (high - low) or max(abs(high), 1e-6)
    size = 10 ** math.floor(math.log10(span / count))
    step = next(size * m for m in (1, 2, 2.5, 5, 10) if span / (size * m) <= count)
    first, last = math.floor(low / step + 1e-9), math.ceil(high / step - 1e-9)
    return [index * step for index in range(first, max(last, first + 1) + 1)]


def _text(x: float, y: float, text: str, size: int = 12, color: str = MUTED, **more: Any) -> str:
    extra = "".join(f' {key.replace("_", "-")}="{value}"' for key, value in more.items())
    place = f'x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}"{extra}'
    return f"<text {place}>{escape(text)}</text>"


def curves(title: str, note: str, scratch: Sequence[float], peft: Sequence[float]) -> str:
    """Raw losses, one point per update. Nothing is smoothed."""
    if len(scratch) != len(peft) or len(scratch) < 2:
        raise ValueError("the two curves need the same number of updates")
    count = len(scratch)
    gaps = [abs(a - b) for a, b in zip(scratch, peft, strict=True)]
    parts = [
        _text(LEFT, 30, title, 16, INK, font_weight=600),
        _text(LEFT, 50, note),
        # The PEFT line is wider and lies below, because equal curves would hide each other.
        f'<line x1="{LEFT}" x2="{LEFT + 22}" y1="70" y2="70" stroke="{ORANGE}" stroke-width="6" '
        'stroke-linecap="round"/>',
        _text(LEFT + 30, 74, "PEFT", color=INK),
        f'<line x1="{LEFT + 84}" x2="{LEFT + 106}" y1="70" y2="70" stroke="{BLUE}" '
        'stroke-width="2" stroke-linecap="round"/>',
        _text(LEFT + 114, 74, "Scratch LoRA", color=INK),
    ]

    def x(update: int) -> float:
        return LEFT + (update - 1) / (count - 1) * (WIDTH - LEFT - RIGHT)

    def panel(index: int, label: str, lines: list[tuple[Sequence[float], str, int]]) -> None:
        top, height = PANELS[index]
        values = [value for line, _, _ in lines for value in line]
        # The difference is drawn on a scale of at least 0.001, so rounding noise looks like noise.
        ticks = _ticks(0.0, max(*values, 1e-3)) if index else _ticks(min(values), max(values))
        low, high = ticks[0], ticks[-1]

        def y(value: float) -> float:
            return top + height - (value - low) / (high - low) * height

        parts.append(_text(LEFT, top - 8, label, color=INK))
        for tick in ticks:
            parts.append(
                f'<line x1="{LEFT}" x2="{WIDTH - RIGHT}" y1="{y(tick):.1f}" y2="{y(tick):.1f}" '
                f'stroke="{GRID}"/>'
            )
            parts.append(_text(LEFT - 8, y(tick) + 4, f"{tick:.6g}", text_anchor="end"))
        for line, color, width in lines:
            points = " ".join(f"{x(i + 1):.1f},{y(value):.1f}" for i, value in enumerate(line))
            parts.append(
                f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="{width}" '
                'stroke-linejoin="round" stroke-linecap="round"/>'
            )

    panel(0, "Training loss", [(peft, ORANGE, 6), (scratch, BLUE, 2)])
    worst = max(gaps)
    label = f"Absolute difference, largest {worst:.3g}"
    panel(1, label, [(gaps, INK, 2)])
    bottom = sum(PANELS[1]) + 20
    for update in sorted({1, *(round(t) for t in _ticks(1, count) if 1 < t < count), count}):
        parts.append(_text(x(update), bottom, str(update), text_anchor="middle"))
    parts.append(_text((LEFT + WIDTH - RIGHT) / 2, bottom + 20, "Update", text_anchor="middle"))
    height = bottom + 36
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" '
        f'height="{height}" font-family="system-ui, sans-serif" role="img" '
        f'aria-label="{escape(title)}. {escape(label)}.">\n'
        f'<rect width="100%" height="100%" fill="{SURFACE}"/>\n' + "\n".join(parts) + "\n</svg>\n"
    )
