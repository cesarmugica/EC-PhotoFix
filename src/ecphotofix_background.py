"""EC-PhotoFix — quitar el fondo (1.5.0).

Dos maneras de encontrar el fondo (la «máscara»: 255 = figura, 0 = fondo):
- «flat» (fondo liso o degradado): se empieza por las orillas de la imagen y se avanza de punto en punto mientras
  el color cambie poquito respecto al vecino (así sigue un degradado) y no se aleje demasiado del color de las orillas.
  Instantáneo y sin modelo.
- «ai» (fondo complicado): ISNet (DIS, Apache-2.0) con onnxruntime en el procesador.
- «auto»: si las orillas son un fondo liso, «flat»; si no, «ai».

Y tres maneras de dejar el fondo nuevo: transparente, blanco o un color. En la orilla de la figura se «desmezcla»
el color del fondo viejo, para que no quede un halo (por ejemplo, una rayita blanca alrededor).
"""

from __future__ import annotations

import contextlib
import os
import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

METHODS = ("auto", "flat", "ai")
MODEL_FILE = "isnet-general-use.onnx"
WORK_SIDE = 640          # el método liso trabaja a este tamaño (luego la máscara se agranda suave)
MAX_MASK_SIDE = 4096


def find_model(*folders: Path) -> Path | None:
    override = os.environ.get("ECPF_BG_MODEL")
    if override:
        return Path(override) if Path(override).is_file() else None
    for folder in folders:
        if (folder / MODEL_FILE).is_file():
            return folder / MODEL_FILE
    return None


def parse_fill(fill: str) -> tuple[int, int, int] | None:
    """None = transparente; si no, el color (blanco o «#rrggbb»)."""
    if fill == "white":
        return (255, 255, 255)
    if isinstance(fill, str) and len(fill) == 7 and fill.startswith("#"):
        with contextlib.suppress(ValueError):
            return tuple(int(fill[i:i + 2], 16) for i in (1, 3, 5))  # type: ignore[return-value]
    return None


# ---------------------------------------------------------------------------
# Fondo liso / degradado
# ---------------------------------------------------------------------------
def _limits(tol: int) -> tuple[float, float]:
    """«Qué tan parecido» (0–100) → (cambio máximo entre vecinos, distancia máxima al color de las orillas)."""
    tol = max(0, min(100, int(tol)))
    return 3.0 + tol * 0.12, 25.0 + tol * 1.1


def flat_mask(img: Image.Image, tol: int = 50, holes: bool = False) -> tuple[Image.Image, float]:
    """Máscara (tamaño de trabajo) y qué parte de las orillas resultó fondo (para decidir en «auto»)."""
    small = img.convert("RGB")
    small.thumbnail((WORK_SIDE, WORK_SIDE), Image.Resampling.BILINEAR)
    a = np.asarray(small, dtype=np.float32)
    h, w = a.shape[:2]
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    ref = np.median(border, axis=0)
    step, far = _limits(tol)
    # cambio con los 4 vecinos (el mayor): en el fondo es chico, en la orilla de la figura es grande
    diff = np.zeros((h, w), np.float32)
    for dy, dx in ((0, 1), (1, 0)):
        d = np.sqrt(((a[dy:, dx:] - a[:h - dy, :w - dx]) ** 2).sum(-1))
        diff[dy:, dx:] = np.maximum(diff[dy:, dx:], d)
        diff[:h - dy, :w - dx] = np.maximum(diff[:h - dy, :w - dx], d)
    near = np.sqrt(((a - ref) ** 2).sum(-1)) < far
    cand = (diff < step) & near
    # lo que toca las orillas y está conectado = fondo (relleno desde cada punto de la orilla)
    # .copy(): una imagen hecha desde numpy es de solo lectura y floodfill no haría nada (sin avisar)
    m = Image.fromarray(np.where(cand, 255, 0).astype(np.uint8), "L").copy()
    px = m.load()
    edge = [(x, 0) for x in range(w)] + [(x, h - 1) for x in range(w)] + [(0, y) for y in range(h)] + [(w - 1, y) for y in range(h)]
    for xy in edge:
        if px[xy] == 255:
            ImageDraw.floodfill(m, xy, 128)
    arr = np.asarray(m).copy()
    if holes:  # huecos encerrados (centro de una «O», entre brazo y cuerpo) del mismo color del fondo
        left = np.argwhere(arr == 255)
        tried = 0
        while left.size and tried < 400:
            y, x = left[0]
            ImageDraw.floodfill(m, (int(x), int(y)), 64)
            arr = np.asarray(m).copy()
            region = arr == 64
            ok = region.sum() >= 0.0005 * h * w and np.sqrt(((a[region].mean(0) - ref) ** 2).sum()) < far * 0.6
            arr[region] = 128 if ok else 1
            m = Image.fromarray(arr, "L").copy()
            px = m.load()
            left = np.argwhere(arr == 255)
            tried += 1
    bg = Image.fromarray(np.where(arr == 128, 255, 0).astype(np.uint8), "L")
    # tapar «poros» del ruido o de los cuadritos del JPG dentro del fondo, sin comerse la figura
    bg = bg.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
    bgm = np.asarray(bg) > 127
    border_bg = float(np.concatenate([bgm[0], bgm[-1], bgm[:, 0], bgm[:, -1]]).mean())
    alpha = edge_alpha(a, bgm)
    fg = Image.fromarray((alpha * 255 + 0.5).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(0.6))
    return fg, border_bg


def edge_alpha(a: np.ndarray, bgm: np.ndarray, band: int = 4) -> np.ndarray:
    """Transparencia de la orilla por color: en la franja entre fondo y figura, cada punto se compara con el color
    del fondo (B) y el de la figura (F) de esa zona: α = qué tanto se parece a F (proyección de C−B sobre F−B).
    Un gris entre el negro de la figura y el blanco del fondo queda medio transparente: sin rayitas ni grumos."""
    bg_img = Image.fromarray(np.where(bgm, 255, 0).astype(np.uint8), "L")
    near = np.asarray(bg_img.filter(ImageFilter.MaxFilter(2 * band + 1))) > 127
    fg_core = ~near                       # figura segura (lejos del fondo)
    zone = near & ~bgm                    # la franja de la orilla
    alpha = np.where(bgm, 0.0, 1.0).astype(np.float32)
    if not zone.any() or not fg_core.any():
        return alpha
    wb, wf = bgm.astype(np.float32), fg_core.astype(np.float32)
    db, df = _blur(wb, 6), _blur(wf, 6)
    B = np.stack([_blur(a[..., c] * wb, 6) for c in range(3)], -1) / np.maximum(db, 1e-4)[..., None]
    F = np.stack([_blur(a[..., c] * wf, 6) for c in range(3)], -1) / np.maximum(df, 1e-4)[..., None]
    fb = F - B
    den = (fb ** 2).sum(-1)
    t = ((a - B) * fb).sum(-1) / np.maximum(den, 1.0)
    ok = zone & (db > 1e-3) & (df > 1e-3) & (den > 400)   # si figura y fondo se parecen mucho, no se adivina
    alpha[ok] = np.clip(t[ok], 0, 1)
    return alpha


# ---------------------------------------------------------------------------
# IA (ISNet)
# ---------------------------------------------------------------------------
class AIRemover:
    def __init__(self, model: Path, log: Callable[[str], None] = lambda m: None, gpu: bool = False) -> None:
        self.model, self.log, self.gpu = model, log, gpu
        self._sess = None
        self.device = ""
        self.lock = threading.Lock()

    def set_gpu(self, flag: bool) -> None:
        """3.8.1: «Usar preferentemente la tarjeta de video» (se vuelve a cargar al cambiar)."""
        with self.lock:
            if flag != self.gpu:
                self.gpu, self._sess = flag, None

    def mask(self, img: Image.Image) -> Image.Image:
        import ecphotofix_gpu as G

        with self.lock:
            if self._sess is None:
                def probe(sess):
                    i = sess.get_inputs()[0]
                    return {i.name: G.pattern(1024, 1024) - 0.5}
                self._sess, self.device = G.session(self.model, self.gpu, probe, self.log, "Fondo (IA)")
            x = img.convert("RGB").resize((1024, 1024), Image.Resampling.LANCZOS)
            arr = (np.asarray(x, dtype=np.float32) / 255.0 - 0.5).transpose(2, 0, 1)[None]
            y = self._sess.run(None, {self._sess.get_inputs()[0].name: np.ascontiguousarray(arr)})[0][0, 0]
        y = (y - y.min()) / max(float(y.max() - y.min()), 1e-6)
        # quitar lo «medio transparente» que deja la IA en zonas dudosas (fantasmas), dejando la orilla suave
        y = np.clip((y - 0.08) / 0.84, 0, 1)
        y = y * y * (3 - 2 * y)
        return Image.fromarray((y * 255 + 0.5).astype(np.uint8), "L")


# ---------------------------------------------------------------------------
def make_mask(img: Image.Image, method: str, tol: int, holes: bool, ai: AIRemover | None) -> tuple[Image.Image, Image.Image, str]:
    """(máscara del tamaño de «img», color del fondo viejo en chiquito, método que se usó)."""
    used = method if method in METHODS else "auto"
    fg = None
    if used in ("auto", "flat"):
        fg, border_bg = flat_mask(img, tol, holes)
        if used == "auto":
            covered = 1 - float(np.asarray(fg).mean()) / 255
            used = "flat" if (border_bg >= 0.85 and covered >= 0.08) or ai is None else "ai"
    if used == "ai":
        if ai is None:
            raise RuntimeError("Falta el modelo para quitar fondos complicados. Reinstala EC-PhotoFix.")
        fg = ai.mask(img)
    assert fg is not None
    w, h = img.size
    k = min(1.0, MAX_MASK_SIDE / max(w, h))
    mask = fg.resize((max(1, round(w * k)), max(1, round(h * k))), Image.Resampling.BILINEAR)
    return mask, old_background(img, fg), used


def _blur(arr: np.ndarray, r: int) -> np.ndarray:
    """Desenfoque (3 pasadas de promedio en caja ≈ gaussiano), para números con decimales."""
    out = arr.astype(np.float32)
    for _ in range(3):
        for axis in (0, 1):
            pad = [(0, 0), (0, 0)]
            pad[axis] = (r + 1, r)
            c = np.cumsum(np.pad(out, pad, mode="edge"), axis=axis)
            out = (np.take(c, range(2 * r + 1, c.shape[axis]), axis=axis) - np.take(c, range(0, c.shape[axis] - 2 * r - 1), axis=axis)) / (2 * r + 1)
    return out


def old_background(img: Image.Image, fg: Image.Image, size: int = 256) -> Image.Image:
    """Cómo es el fondo viejo en cada zona (en chiquito), para desmezclarlo de la orilla de la figura."""
    small = img.convert("RGB").resize((size, size), Image.Resampling.BOX)
    weight = np.asarray(Image.eval(fg.resize((size, size), Image.Resampling.BILINEAR), lambda v: 255 - v), np.float32) / 255
    weight = np.where(weight > 0.9, 1.0, 0.0).astype(np.float32)
    a = np.asarray(small, np.float32)
    if weight.sum() < 1:
        ref = a.reshape(-1, 3).mean(0)
        return Image.new("RGB", (size, size), tuple(int(v) for v in ref))
    num = np.stack([_blur(a[..., c] * weight, 10) for c in range(3)], -1)
    den = _blur(weight, 10)[..., None]
    ref = (a * weight[..., None]).reshape(-1, 3).sum(0) / weight.sum()
    out = np.where(den > 1e-3, num / np.maximum(den, 1e-3), ref)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")


def apply(im: Image.Image, mask: Image.Image, old_bg: Image.Image, fill: str) -> Image.Image:
    """Aplica la máscara a «im» (cualquier tamaño): transparente o sobre un color, desmezclando la orilla. Por franjas
    (para no gastar memoria en imágenes de 8192 px)."""
    color = parse_fill(fill)
    w, h = im.size
    alpha_in = np.asarray(im.getchannel("A")) if im.mode == "RGBA" else None
    rgb = im.convert("RGB")
    m = mask.resize((w, h), Image.Resampling.BILINEAR)
    b = old_bg.resize((w, h), Image.Resampling.BILINEAR)
    out = np.empty((h, w, 4 if color is None else 3), np.uint8)
    for y0 in range(0, h, 512):
        y1 = min(h, y0 + 512)
        c = np.asarray(rgb.crop((0, y0, w, y1)), np.float32)
        a = np.asarray(m.crop((0, y0, w, y1)), np.float32)[..., None] / 255
        if alpha_in is not None:
            a = a * (alpha_in[y0:y1, :, None] / 255)
        old = np.asarray(b.crop((0, y0, w, y1)), np.float32)
        # color de la figura sin el fondo viejo, solo en la orilla (C = a·F + (1−a)·B  →  F = (C − (1−a)·B) / a);
        # donde es casi toda figura o casi todo fondo se deja el color tal cual (si no, la textura del fondo se cuela)
        edge = (a > 0.02) & (a < 0.98)
        f = np.clip(np.where(edge, (c - (1 - a) * old) / np.maximum(a, 0.3), c), 0, 255)
        if color is None:
            out[y0:y1, :, :3] = f.astype(np.uint8)
            out[y0:y1, :, 3] = np.clip(a[..., 0] * 255 + 0.5, 0, 255).astype(np.uint8)
        else:
            out[y0:y1] = np.clip(a * f + (1 - a) * np.array(color, np.float32), 0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGBA" if color is None else "RGB")
