"""EC-PhotoFix — retoque a mano (1.7.0): 🩹 Corrector y 🎯 Clonador.

Los trazos llegan en coordenadas «normalizadas» (0–1 del ancho y alto), así sirven igual para la imagen mejorada
(grande) y para la copia que se usa al mezclar con la Intensidad (tamaño original).
- Corrector: rellena lo pintado con LaMa (o, si no está, estirando desde las orillas).
- Clonador: copia lo que está desplazado «offset» respecto a lo pintado (Alt + clic marca de dónde), con orilla suave.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import ecphotofix_oldphoto as oldmod

MAX_POINTS = 4000


def clean_stroke(points, radius) -> tuple[list[tuple[float, float]], float]:
    """Valida el trazo que manda la ventana. Lanza ValueError si viene raro."""
    if not isinstance(points, list) or not points or len(points) > MAX_POINTS:
        raise ValueError("trazo inválido")
    pts = []
    for p in points:
        if not (isinstance(p, (list, tuple)) and len(p) == 2):
            raise ValueError("punto inválido")
        x, y = float(p[0]), float(p[1])
        if not (-0.1 <= x <= 1.1 and -0.1 <= y <= 1.1):
            raise ValueError("punto fuera de la imagen")
        pts.append((x, y))
    r = float(radius)
    if not 0.0005 <= r <= 0.3:
        raise ValueError("tamaño de pincel inválido")
    return pts, r


def stroke_mask(size: tuple[int, int], points: list[tuple[float, float]], radius: float, soft: float = 0.0) -> Image.Image:
    """El trazo como máscara (255 = pintado) del tamaño «size». «radius» es fracción del ancho."""
    w, h = size
    r = max(1.0, radius * w)
    m = Image.new("L", size, 0)
    d = ImageDraw.Draw(m)
    xy = [(x * w, y * h) for x, y in points]
    if len(xy) > 1:
        d.line(xy, fill=255, width=max(1, round(2 * r)), joint="curve")
    for x, y in xy:
        d.ellipse((x - r, y - r, x + r, y + r), fill=255)
    if soft > 0:
        m = m.filter(ImageFilter.GaussianBlur(max(0.5, soft * r)))
    return m


def _split(img: Image.Image) -> tuple[Image.Image, Image.Image | None]:
    return img.convert("RGB"), (img.getchannel("A") if img.mode == "RGBA" else None)


def _join(rgb: Image.Image, alpha: Image.Image | None) -> Image.Image:
    if alpha is None:
        return rgb
    rgb.putalpha(alpha)
    return rgb


def heal(img: Image.Image, points, radius, restorer: oldmod.OldPhotoRestorer | None) -> Image.Image:
    """🩹 Corrector: rellena lo pintado con lo que hay alrededor."""
    rgb, alpha = _split(img)
    mask = stroke_mask(rgb.size, points, radius)
    mask = mask.filter(ImageFilter.MaxFilter(3))  # un poquito más, para no dejar orilla de la motita
    filler = restorer if restorer is not None and restorer.lama_path is not None else oldmod.OldPhotoRestorer(None, None, lambda m: None)
    return _join(filler.inpaint(rgb, mask), alpha)


def clone(img: Image.Image, points, radius, offset) -> Image.Image:
    """🎯 Clonador: en lo pintado pone lo que hay en (punto + offset), con orilla suave. «offset» normalizado."""
    rgb, alpha = _split(img)
    w, h = rgb.size
    dx, dy = round(float(offset[0]) * w), round(float(offset[1]) * h)
    mask = np.asarray(stroke_mask(rgb.size, points, radius, soft=0.25), np.float32)[..., None] / 255
    a = np.asarray(rgb, np.float32)
    # la imagen corrida (dx, dy): en cada punto, el color del origen; fuera de la imagen se repite la orilla
    pad = max(abs(dx), abs(dy)) + 1
    p = np.pad(a, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    src = p[pad + dy:pad + dy + h, pad + dx:pad + dx + w]
    out = a * (1 - mask) + src * mask
    return _join(Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8), "RGB"), alpha)
