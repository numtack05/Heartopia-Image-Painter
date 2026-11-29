from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

from PIL import Image, ImageEnhance


RGB = Tuple[int, int, int]


@dataclass
class PixelGrid:
    w: int
    h: int
    pixels: List[RGB]  # row-major

    def get(self, x: int, y: int) -> RGB:
        return self.pixels[y * self.w + x]


def load_prepared_image(
    path: str,
    brightness: int = 100,
    contrast: int = 100,
    saturation: int = 100,
    sharpness: int = 100,
) -> Image.Image:
    """Load an image, apply non-destructive adjustments, and return RGB pixels."""
    img = Image.open(path).convert("RGBA")

    # Composite alpha over white, so transparent areas become white.
    bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
    img = Image.alpha_composite(bg, img)

    img = img.convert("RGB")
    img = ImageEnhance.Brightness(img).enhance(max(0, int(brightness)) / 100.0)
    img = ImageEnhance.Contrast(img).enhance(max(0, int(contrast)) / 100.0)
    img = ImageEnhance.Color(img).enhance(max(0, int(saturation)) / 100.0)
    img = ImageEnhance.Sharpness(img).enhance(max(0, int(sharpness)) / 100.0)
    return img


def load_and_resize_to_grid(
    path: str,
    w: int,
    h: int,
    brightness: int = 100,
    contrast: int = 100,
    saturation: int = 100,
    sharpness: int = 100,
) -> PixelGrid:
    img = load_prepared_image(path, brightness, contrast, saturation, sharpness)
    img = img.resize((w, h), resample=Image.Resampling.LANCZOS)
    pixels = list(img.getdata())
    return PixelGrid(w=w, h=h, pixels=[(int(r), int(g), int(b)) for (r, g, b) in pixels])
