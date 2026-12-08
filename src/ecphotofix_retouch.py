"""EC-PhotoFix — retoque a mano (1.7.0): 🩹 Corrector y 🎯 Clonador.

Los trazos llegan en coordenadas «normalizadas» (0–1 del ancho y alto), así sirven igual para la imagen mejorada
(grande) y para la copia que se usa al mezclar con la Intensidad (tamaño original).
- Corrector: rellena lo pintado con LaMa (o, si no está, estirando desde las orillas).
- Clonador: copia lo que está desplazado «offset» respecto a lo pintado (Alt + clic marca de dónde), con orilla suave.
"""

from __future__ import annotations

from pathlib import Path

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


def _box(size: tuple[int, int], points, radius: float, margin: float, min_side: int = 0) -> tuple[int, int, int, int]:
    """3.8.2: el cuadro de la imagen que toca el trazo (+ margen), para no trabajar la foto entera.
    «min_side»: que mida al menos eso por lado (LaMa necesita ver alrededor), sin salirse de la imagen."""
    w, h = size
    r = max(1.0, radius * w)
    xs = [x * w for x, _ in points]
    ys = [y * h for _, y in points]
    x0, x1 = min(xs) - r - margin, max(xs) + r + margin
    y0, y1 = min(ys) - r - margin, max(ys) + r + margin
    for lo, hi, full, axis in ((x0, x1, w, "x"), (y0, y1, h, "y")):
        need = min(full, min_side) - (hi - lo)
        if need > 0:
            lo, hi = lo - need / 2, hi + need / 2
        lo, hi = max(0, int(lo)), min(full, int(np.ceil(hi)))
        if hi - lo < min(full, min_side):           # pegado a una orilla: crecer hacia adentro
            lo, hi = (0, min(full, min_side)) if lo == 0 else (max(0, full - min_side), full)
        if axis == "x":
            x0, x1 = lo, hi
        else:
            y0, y1 = lo, hi
    return max(0, x0), max(0, y0), max(x0 + 1, x1), max(y0 + 1, y1)


def _local(points, radius, size, box):
    """Trazo en coordenadas del pedazo recortado."""
    w, h = size
    x0, y0, x1, y1 = box
    cw, ch = x1 - x0, y1 - y0
    return [((x * w - x0) / cw, (y * h - y0) / ch) for x, y in points], radius * w / cw


def _heal_whole(img: Image.Image, points, radius, restorer) -> Image.Image:
    rgb, alpha = _split(img)
    mask = stroke_mask(rgb.size, points, radius)
    mask = mask.filter(ImageFilter.MaxFilter(3))  # un poquito más, para no dejar orilla de la motita
    filler = restorer if restorer is not None and restorer.lama_path is not None else oldmod.OldPhotoRestorer(None, None, lambda m: None)
    return _join(filler.inpaint(rgb, mask), alpha)


def heal(img: Image.Image, points, radius, restorer: oldmod.OldPhotoRestorer | None) -> Image.Image:
    return heal_box(img, points, radius, restorer)[0]


def heal_box(img: Image.Image, points, radius, restorer) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """🩹 Corrector: rellena lo pintado con lo que hay alrededor. Solo trabaja el pedazo del trazo
    (mínimo 512 px por lado, lo que ve LaMa de una vez), y lo pega en su lugar."""
    r = max(1.0, radius * img.width)
    box = _box(img.size, points, radius, margin=max(3 * r, 48), min_side=oldmod.TILE)
    lpts, lr = _local(points, radius, img.size, box)
    out = img.copy()
    out.paste(_heal_whole(img.crop(box), lpts, lr, restorer), box[:2])
    return out, box


def clone(img: Image.Image, points, radius, offset) -> Image.Image:
    return clone_box(img, points, radius, offset)[0]


def clone_box(img: Image.Image, points, radius, offset) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """🎯 Clonador: en lo pintado pone lo que hay en (punto + offset), con orilla suave. «offset» normalizado.
    Solo trabaja el pedazo del trazo; lo que cae fuera de la imagen repite la orilla."""
    w, h = img.size
    dx, dy = round(float(offset[0]) * w), round(float(offset[1]) * h)
    r = max(1.0, radius * w)
    box = _box(img.size, points, radius, margin=r * 0.25 * 3 + 3)   # lo que alcanza la orilla suave
    x0, y0, x1, y1 = box
    lpts, lr = _local(points, radius, img.size, box)
    rgb, alpha = _split(img.crop(box))
    mask = np.asarray(stroke_mask(rgb.size, lpts, lr, soft=0.25), np.float32)[..., None] / 255
    a = np.asarray(rgb, np.float32)
    full = np.asarray(img.convert("RGB")) if img.mode != "RGB" else np.asarray(img)
    ys = np.clip(np.arange(y0, y1) + dy, 0, h - 1)
    xs = np.clip(np.arange(x0, x1) + dx, 0, w - 1)
    src = full[ys][:, xs].astype(np.float32)
    patch = _join(Image.fromarray(np.clip(a * (1 - mask) + src * mask + 0.5, 0, 255).astype(np.uint8), "RGB"), alpha)
    out = img.copy()
    out.paste(patch, box[:2])
    return out, box


def save_work(img: Image.Image, path_no_ext: Path) -> Path:
    """3.8.2: la imagen de trabajo del retoque, sin comprimir (rápido). Con transparencia, PNG sin comprimir."""
    if img.mode == "RGB":
        path = path_no_ext.with_suffix(".bmp")
        img.save(path)
    else:
        path = path_no_ext.with_suffix(".png")
        img.save(path, compress_level=0)
    return path
