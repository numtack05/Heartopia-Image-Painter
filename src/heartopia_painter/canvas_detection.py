"""Best-effort detection of Heartopia's visible, blank drawing canvas.

The game renders the drawable part of its canvas as a large, very light neutral
rectangle.  Looking for that area is considerably more repeatable than asking
the user to trace it with a mouse, while still avoiding any game-specific fixed
coordinates.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import exp, log
from typing import Optional, Tuple

import mss
from PIL import Image


@dataclass(frozen=True)
class DetectedCanvas:
    """Canvas rectangle in absolute screen coordinates, plus a confidence."""

    rect: Tuple[int, int, int, int]
    confidence: float


def _is_canvas_pixel(r: int, g: int, b: int) -> bool:
    """Return whether a pixel resembles the near-white unpainted canvas."""
    # The blue channel rules out the warm wooden frame and beige UI panels.
    # A small channel spread keeps white canvas stripes while rejecting colours.
    return min(r, g, b) >= 225 and max(r, g, b) - min(r, g, b) <= 34


def _components(image: Image.Image):
    """Yield (left, top, right, bottom, pixels) for light connected areas."""
    rgb = image.convert("RGB")
    width, height = rgb.size
    raw = rgb.tobytes()
    mask = bytearray(width * height)
    for i in range(width * height):
        offset = i * 3
        if _is_canvas_pixel(raw[offset], raw[offset + 1], raw[offset + 2]):
            mask[i] = 1

    seen = bytearray(width * height)
    for start, enabled in enumerate(mask):
        if not enabled or seen[start]:
            continue
        seen[start] = 1
        todo = deque([start])
        left = right = start % width
        top = bottom = start // width
        count = 0
        while todo:
            idx = todo.popleft()
            x, y = idx % width, idx // width
            count += 1
            left, right = min(left, x), max(right, x)
            top, bottom = min(top, y), max(bottom, y)
            if x and mask[idx - 1] and not seen[idx - 1]:
                seen[idx - 1] = 1
                todo.append(idx - 1)
            if x + 1 < width and mask[idx + 1] and not seen[idx + 1]:
                seen[idx + 1] = 1
                todo.append(idx + 1)
            if y and mask[idx - width] and not seen[idx - width]:
                seen[idx - width] = 1
                todo.append(idx - width)
            if y + 1 < height and mask[idx + width] and not seen[idx + width]:
                seen[idx + width] = 1
                todo.append(idx + width)
        yield left, top, right + 1, bottom + 1, count


def detect_canvas(expected_size: Tuple[int, int]) -> Optional[DetectedCanvas]:
    """Detect the visible unpainted canvas on the primary display.

    ``expected_size`` is the selected preset grid size.  It is used only for
    its aspect ratio: screen size and the canvas' actual pixel size may vary.
    Returns ``None`` instead of guessing when no suitably rectangular area is
    present (for example, when the canvas is covered by a dialog).
    """
    grid_w, grid_h = expected_size
    if grid_w <= 0 or grid_h <= 0:
        return None
    expected_ratio = grid_w / grid_h

    with mss.mss() as sct:
        monitor = sct.monitors[1]  # primary monitor; coordinates match mouse input
        shot = sct.grab(monitor)
        original = Image.frombytes("RGB", shot.size, shot.rgb)

    # Half resolution is plenty for a canvas hundreds of pixels wide and makes
    # the connected-component scan quick even on 1920x1080 displays.
    scale = min(1.0, 960.0 / original.width, 540.0 / original.height)
    if scale < 1.0:
        small = original.resize(
            (round(original.width * scale), round(original.height * scale)),
            Image.Resampling.BILINEAR,
        )
    else:
        small = original

    best: Optional[tuple[float, tuple[int, int, int, int]]] = None
    image_w, image_h = small.size
    for left, top, right, bottom, pixels in _components(small):
        width, height = right - left, bottom - top
        if width < 50 or height < 50:
            continue
        # Edge-touching regions are usually desktop/window backgrounds, not a
        # canvas displayed inside the game's drawing UI.
        if left == 0 or top == 0 or right == image_w or bottom == image_h:
            continue
        ratio = width / height
        rectangularity = pixels / (width * height)
        aspect_score = exp(-5.0 * abs(log(ratio / expected_ratio)))
        size_score = min(1.0, (width * height) / (180.0 * 180.0))
        score = aspect_score * rectangularity * (0.55 + 0.45 * size_score)
        if best is None or score > best[0]:
            best = (score, (left, top, right, bottom))

    if best is None or best[0] < 0.60:
        return None

    score, (left, top, right, bottom) = best
    # Expand the downsampled component back to physical screen coordinates.
    x = int(round(monitor["left"] + left / scale))
    y = int(round(monitor["top"] + top / scale))
    width = int(round((right - left) / scale))
    height = int(round((bottom - top) / scale))
    return DetectedCanvas((x, y, width, height), score)
