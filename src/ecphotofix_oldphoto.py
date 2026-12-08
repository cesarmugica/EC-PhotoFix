"""EC-PhotoFix — «🕰️ Foto vieja» (1.6.0): quitar rayones y polvo, y recuperar el color.

1. Encontrar rayones, dobleces y grietas con el detector de «Bringing Old Photos Back to Life» (Microsoft, MIT),
   igual que sus autores: en gris, a 256 px del lado corto, probabilidad ≥ 0.4. Más el polvo (puntitos oscuros).
2. Rellenar con LaMa (Apache-2.0), por pedazos de 512×512 con margen, solo donde hay daño.
3. Recuperar el color con cuidado: más contraste (igual en los 3 canales, sin cambiar el tono) y quitar parte del
   tinte (sepia/amarillo), sin dejarla fría ni azul.

Todo en el procesador con onnxruntime. Si falta algún modelo, se salta ese paso (la foto igual se mejora).
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageFilter

DETECTOR_FILES = ("scratch-detector-fp16.onnx", "scratch-detector.onnx")
LAMA_FILE = "lama-512.onnx"
TILE, STEP = 512, 384


def find_models(*folders: Path) -> tuple[Path | None, Path | None]:
    override = os.environ.get("ECPF_OLD_MODELS")
    for folder in ([Path(override)] if override else []) + list(folders):
        det = next((folder / f for f in DETECTOR_FILES if (folder / f).is_file()), None)
        lama = folder / LAMA_FILE if (folder / LAMA_FILE).is_file() else None
        if det or lama:
            return det, lama
    return None, None


def _probe_detector(sess):
    import ecphotofix_gpu as G

    return {sess.get_inputs()[0].name: (G.pattern(256, 256, 1) - 0.5) / 0.5}


def _probe_lama(sess):
    import ecphotofix_gpu as G

    names = [i.name for i in sess.get_inputs()]
    m = np.zeros((1, 1, TILE, TILE), np.float32)
    m[..., TILE // 3: TILE // 2, TILE // 5: 4 * TILE // 5] = 1   # una «grieta» a rellenar
    return {names[0]: G.pattern(TILE, TILE), names[1]: m}


class OldPhotoRestorer:
    def __init__(self, detector: Path | None, lama: Path | None, log: Callable[[str], None]) -> None:
        self.detector_path, self.lama_path, self.log = detector, lama, log
        self._det = self._lama = None
        self.gpu = False   # 3.8.1: «Usar preferentemente la tarjeta de video»
        self.lock = threading.Lock()

    def set_gpu(self, flag: bool) -> None:
        with self.lock:
            if flag != self.gpu:
                self.gpu, self._det, self._lama = flag, None, None

    def _session(self, path: Path, probe, name: str):
        import ecphotofix_gpu as G

        return G.session(path, self.gpu, probe, self.log, name)[0]

    # ---------- 1. encontrar ----------
    def detect(self, img: Image.Image) -> Image.Image:
        """Máscara del daño (255 = rayón/polvo), del tamaño de «img»."""
        w, h = img.size
        gray = img.convert("L")
        found = np.zeros((h, w), bool)
        if self.detector_path is not None:
            if self._det is None:
                self._det = self._session(self.detector_path, _probe_detector, "Rayones")
            det = self._det   # aunque cambien la opción a media foto, esta sigue con la misma sesión
            k = 256 / min(w, h)  # como los autores: 256 px del lado corto, múltiplos de 16
            sw, sh = max(16, round(w * k / 16) * 16), max(16, round(h * k / 16) * 16)
            x = (np.asarray(gray.resize((sw, sh), Image.Resampling.BILINEAR), np.float32) / 255.0 - 0.5) / 0.5
            p = det.run(None, {"input": x[None, None]})[0][0, 0]
            prob = Image.fromarray((np.clip(p, 0, 1) * 255).astype(np.uint8), "L").resize((w, h), Image.Resampling.BILINEAR)
            found |= np.asarray(prob) >= 102  # 0.4
        # polvo: puntitos oscuros chiquitos (lo que queda por debajo de su «cierre»)
        r = max(5, round(min(w, h) / 200) * 2 + 1)
        closed = gray.filter(ImageFilter.MaxFilter(r)).filter(ImageFilter.MinFilter(r))
        dust = (np.asarray(closed, np.int16) - np.asarray(gray, np.int16)) > 32  # más bajo confunde el granito con polvo
        found |= dust
        mask = Image.fromarray(np.where(found, 255, 0).astype(np.uint8), "L").copy()
        grow = max(3, round(min(w, h) / 300) * 2 + 1)  # cubrir también la sombrita del doblez
        return mask.filter(ImageFilter.MaxFilter(grow))

    # ---------- 2. rellenar ----------
    def inpaint(self, img: Image.Image, mask: Image.Image, progress: Callable[[float], None] = lambda p: None) -> Image.Image:
        m = np.asarray(mask) > 127
        if not m.any():
            return img
        a = np.asarray(img.convert("RGB"), np.float32) / 255.0
        h, w = m.shape
        if self.lama_path is None:
            out = _diffuse(a, m)
        else:
            if self._lama is None:
                self._lama = self._session(self.lama_path, _probe_lama, "Relleno (LaMa)")
            lama = self._lama
            names = [i.name for i in lama.get_inputs()]
            ph, pw = max(h, TILE), max(w, TILE)
            pad_a = np.pad(a, ((0, ph - h), (0, pw - w), (0, 0)), mode="reflect")
            pad_m = np.pad(m, ((0, ph - h), (0, pw - w)), mode="constant")
            acc = np.zeros_like(pad_a)
            wsum = np.zeros((ph, pw, 1), np.float32)
            ramp = np.minimum(np.arange(TILE) + 1, TILE - np.arange(TILE)).astype(np.float32)
            weight = np.minimum.outer(ramp, ramp)[..., None]  # más peso al centro del pedazo
            ys = list(range(0, ph - TILE + 1, STEP)) or [0]
            xs = list(range(0, pw - TILE + 1, STEP)) or [0]
            if ys[-1] != ph - TILE:
                ys.append(ph - TILE)
            if xs[-1] != pw - TILE:
                xs.append(pw - TILE)
            tiles = [(y, x) for y in ys for x in xs if pad_m[y:y + TILE, x:x + TILE].any()]
            for n, (y, x) in enumerate(tiles):
                im_t = pad_a[y:y + TILE, x:x + TILE].transpose(2, 0, 1)[None]
                m_t = pad_m[y:y + TILE, x:x + TILE].astype(np.float32)[None, None]
                res = lama.run(None, {names[0]: np.ascontiguousarray(im_t), names[1]: m_t})[0][0].transpose(1, 2, 0)
                if res.max() > 2:  # algunos ONNX de LaMa entregan 0–255
                    res = res / 255.0
                acc[y:y + TILE, x:x + TILE] += res * weight
                wsum[y:y + TILE, x:x + TILE] += weight
                progress((n + 1) / len(tiles))
            filled = np.where(wsum > 0, acc / np.maximum(wsum, 1e-6), pad_a)[:h, :w]
            out = np.where(m[..., None], filled, a)
        # orilla suave entre lo rellenado y lo original
        soft = np.asarray(Image.fromarray(np.where(m, 255, 0).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.2)), np.float32)[..., None] / 255
        out = out * soft + a * (1 - soft)
        return Image.fromarray(np.clip(out * 255 + 0.5, 0, 255).astype(np.uint8), "RGB")

    # ---------- todo junto ----------
    def restore(self, img: Image.Image, progress: Callable[[float], None] = lambda p: None) -> tuple[Image.Image, float]:
        """(foto restaurada, qué parte tenía daño). Tamaño igual al de entrada."""
        with self.lock:
            mask = self.detect(img)
            damaged = float((np.asarray(mask) > 127).mean())
            progress(0.15)
            fixed = self.inpaint(img, mask, lambda p: progress(0.15 + 0.75 * p))
            out = restore_color(fixed)
            progress(1.0)
            self.log(f"Foto vieja: daño en {damaged * 100:.1f} % de la imagen")
            return out, damaged


def _diffuse(a: np.ndarray, m: np.ndarray, iters: int = 150) -> np.ndarray:
    """Rellenar sin modelo: estirar desde las orillas (sirve para rayones delgados). De grueso a fino."""
    h, w = m.shape
    small = Image.fromarray((a * 255).astype(np.uint8)).resize((max(1, w // 4), max(1, h // 4)), Image.Resampling.BOX)
    ms = np.asarray(Image.fromarray(np.where(m, 255, 0).astype(np.uint8)).resize(small.size, Image.Resampling.BOX)) > 20
    s = np.asarray(small, np.float32) / 255
    for _ in range(iters):
        p = np.pad(s, ((1, 1), (1, 1), (0, 0)), mode="edge")
        s = np.where(ms[..., None], (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) / 4, s)
    init = np.asarray(Image.fromarray((np.clip(s, 0, 1) * 255).astype(np.uint8)).resize((w, h), Image.Resampling.BILINEAR), np.float32) / 255
    out = np.where(m[..., None], init, a)
    for _ in range(iters):
        p = np.pad(out, ((1, 1), (1, 1), (0, 0)), mode="edge")
        out = np.where(m[..., None], (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]) / 4, out)
    return out


def restore_color(img: Image.Image, unsepia: float = 0.5, chroma: float = 0.7) -> Image.Image:
    """Más contraste (el mismo en los 3 canales: no cambia el tono) y quitar parte del tinte, sin dejarla fría."""
    a = np.asarray(img.convert("RGB"), np.float32)
    lum = a @ np.array([0.299, 0.587, 0.114], np.float32)
    lo, hi = np.percentile(lum, 0.5), np.percentile(lum, 99.5)
    gain = min(1.8, 235.0 / max(hi - lo, 1.0))
    a = (a - lo) * gain + 10
    means = a.reshape(-1, 3).mean(0)
    gray = means.mean()
    a = a * (gray / np.maximum(means, 1)) ** unsepia  # quita «unsepia» del tinte (0.5 = la mitad)
    # las fotos viejas son casi de un solo color: no inventar colores fuertes (el pelo no debe quedar rojo encendido)
    lum2 = (a @ np.array([0.299, 0.587, 0.114], np.float32))[..., None]
    a = lum2 + (a - lum2) * chroma
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGB")
