"""EC-PhotoFix — restaurar caras (1.2.0): RetinaFace encuentra las caras y GFPGAN 1.4 las rehace.

Mismo procedimiento que GFPGAN/facexlib, pero solo con onnxruntime + numpy + Pillow (sin PyTorch ni OpenCV):
1. Encontrar caras y sus 5 puntos (ojos, nariz, comisuras) en la imagen original.
2. Enderezar cada cara a 512×512 con los 5 puntos (como las fotos con que se entrenó GFPGAN).
3. GFPGAN la restaura (ojos, nariz y boca reales en lugar de «pintura»).
4. Regresarla a la imagen ya agrandada por Real-ESRGAN, con orilla suave.

Corre en la tarjeta de video con DirectML (cualquier tarjeta en Windows) y, si no se puede, en el procesador.
"""

from __future__ import annotations

import contextlib
import os
import threading
from itertools import product
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image, ImageFilter

GFPGAN_FILES = ("gfpgan-1.4-fp16.onnx", "gfpgan-1.4.onnx")
DETECTOR_FILE = "retinaface-mobile0.25.onnx"
# Dónde quedan ojos, nariz y comisuras en una cara de 512×512 «como las de entrenamiento» (facexlib, FFHQ)
TEMPLATE_512 = np.array([[192.98138, 239.94708], [318.90277, 240.1936], [256.63416, 314.01935],
                         [201.26117, 371.41043], [313.08905, 371.15118]], dtype=np.float64)
MIN_EYE_DIST = 5      # px en la original: más chica ya no es una cara que se pueda rehacer
MAX_FACES = 40
FILL = (135, 133, 132)  # el gris con que facexlib rellena fuera de la foto


def find_models(*folders: Path) -> tuple[Path, Path] | None:
    """(gfpgan, detector) si están en alguna de las carpetas."""
    override = os.environ.get("ECPF_FACE_MODELS")
    for folder in ([Path(override)] if override else []) + list(folders):
        det = folder / DETECTOR_FILE
        gfp = next((folder / f for f in GFPGAN_FILES if (folder / f).is_file()), None)
        if gfp and det.is_file():
            return gfp, det
    return None


# ---------------------------------------------------------------------------
# Detector (RetinaFace, mobilenet0.25)
# ---------------------------------------------------------------------------
MIN_SIZES = ((16, 32), (64, 128), (256, 512))
STEPS = (8, 16, 32)
VARIANCE = (0.1, 0.2)


def priors(h: int, w: int) -> np.ndarray:
    out = []
    for k, step in enumerate(STEPS):
        fh, fw = -(-h // step), -(-w // step)
        for i, j in product(range(fh), range(fw)):
            for size in MIN_SIZES[k]:
                out.append(((j + 0.5) * step / w, (i + 0.5) * step / h, size / w, size / h))
    return np.asarray(out, dtype=np.float32)


def nms(boxes: np.ndarray, scores: np.ndarray, thresh: float = 0.4) -> list[int]:
    x1, y1, x2, y2 = boxes.T
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size:
        i = order[0]
        keep.append(int(i))
        xx1, yy1 = np.maximum(x1[i], x1[order[1:]]), np.maximum(y1[i], y1[order[1:]])
        xx2, yy2 = np.minimum(x2[i], x2[order[1:]]), np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1 + 1) * np.maximum(0, yy2 - yy1 + 1)
        order = order[1:][inter / (areas[i] + areas[order[1:]] - inter) <= thresh]
    return keep


# ---------------------------------------------------------------------------
# Enderezar: transformación de semejanza (girar, escalar, mover) por mínimos cuadrados (Umeyama)
# ---------------------------------------------------------------------------
def similarity(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Matriz 2×3 que lleva los puntos «src» a «dst» (sin reflejar)."""
    src, dst = np.asarray(src, np.float64), np.asarray(dst, np.float64)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    s0, d0 = src - mu_s, dst - mu_d
    cov = d0.T @ s0 / len(src)
    u, sig, vt = np.linalg.svd(cov)
    d = np.ones(2)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        d[-1] = -1
    rot = u @ np.diag(d) @ vt
    scale = (sig * d).sum() / s0.var(0).sum()
    m = np.zeros((2, 3))
    m[:, :2] = scale * rot
    m[:, 2] = mu_d - scale * rot @ mu_s
    return m


def invert(m: np.ndarray) -> np.ndarray:
    a = np.vstack([m, [0, 0, 1]])
    return np.linalg.inv(a)[:2]


def warp(img: Image.Image, m_out_to_in: np.ndarray, size: tuple[int, int], fill=FILL) -> Image.Image:
    """Pillow: cada punto de la salida toma el color del punto «m·(x,y,1)» de la entrada."""
    a, b, c = m_out_to_in[0]
    d, e, f = m_out_to_in[1]
    return img.transform(size, Image.Transform.AFFINE, (a, b, c, d, e, f), resample=Image.Resampling.BICUBIC, fillcolor=fill)


# ---------------------------------------------------------------------------
class FaceRestorer:
    def __init__(self, gfpgan: Path, detector: Path, log: Callable[[str], None], cpu_only: bool = False,
                 on_cpu_fallback: Callable[[], None] = lambda: None) -> None:
        self.gfpgan_path, self.detector_path, self.log = gfpgan, detector, log
        self._gfp = self._det = None
        self.device = ""
        self.cpu_only = cpu_only                  # 1.2.2: esta PC ya sabe que su tarjeta rehace mal las caras
        self.on_cpu_fallback = on_cpu_fallback    # para recordarlo (lo guarda el servidor en los ajustes)
        self.lock = threading.Lock()

    def _session(self, path: Path, gpu: bool = True):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        available = ort.get_available_providers()
        if gpu and not self.cpu_only and "DmlExecutionProvider" in available:
            # DirectML: cualquier tarjeta de video en Windows. Pide estas dos opciones.
            opts.enable_mem_pattern = False
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            with contextlib.suppress(Exception):
                import ecphotofix_gpu as G

                sess = ort.InferenceSession(str(path), opts, providers=[G.dml(), "CPUExecutionProvider"])
                self.device = "gpu"
                return sess
        self.device = "cpu"
        return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

    def _load(self, gfpgan: bool = True) -> None:
        if self._det is None:
            self._det = self._session(self.detector_path, gpu=False)  # 1.7 MB: en el procesador es instantáneo y seguro
            self.device = ""
        if gfpgan and self._gfp is None:
            self._gfp = self._session(self.gfpgan_path)
            self.log(f"Caras: {self.gfpgan_path.name} en {self.device}")

    # ---------- encontrar ----------
    def detect(self, img: Image.Image, threshold: float = 0.8) -> list[dict]:
        """Caras de la imagen: [{box, score, points (5×2)}], en pixeles de «img»."""
        self._load(gfpgan=False)  # para buscar caras basta el detector (1.7 MB); GFPGAN se carga al rehacerlas
        w, h = img.size
        scale = max(1.0, 640 / min(w, h))  # como facexlib: las chicas se agrandan para encontrar caras chiquitas
        if max(w, h) * scale > 2600:  # y las muy grandes se achican (más rápido; las caras siguen viéndose)
            scale = 2600 / max(w, h)
        work = img.convert("RGB")
        if abs(scale - 1) > 1e-3:
            work = work.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BILINEAR)
        arr = np.asarray(work, dtype=np.float32)[:, :, ::-1] - np.array([104, 117, 123], np.float32)  # BGR, sin media
        x = np.ascontiguousarray(arr.transpose(2, 0, 1)[None])
        loc, conf, landm = self._det.run(None, {"input": x})
        hh, ww = x.shape[2:]
        pr = priors(hh, ww)
        loc, conf, landm = loc[0], conf[0][:, 1], landm[0]
        idx = np.where(conf > threshold)[0]
        if not idx.size:
            return []
        pr, loc, conf, landm = pr[idx], loc[idx], conf[idx], landm[idx]
        centers = pr[:, :2] + loc[:, :2] * VARIANCE[0] * pr[:, 2:]
        sizes = pr[:, 2:] * np.exp(loc[:, 2:] * VARIANCE[1])
        boxes = np.hstack([centers - sizes / 2, centers + sizes / 2]) * np.array([ww, hh, ww, hh]) / scale
        pts = (pr[:, None, :2] + landm.reshape(-1, 5, 2) * VARIANCE[0] * pr[:, None, 2:]) * np.array([ww, hh]) / scale
        faces = []
        for i in nms(boxes, conf):
            eye = float(np.linalg.norm(pts[i][0] - pts[i][1]))
            if eye >= MIN_EYE_DIST:
                faces.append({"box": boxes[i].tolist(), "score": float(conf[i]), "points": pts[i]})
        return faces[:MAX_FACES]

    # ---------- rehacer ----------
    def set_cpu_only(self, flag: bool) -> None:
        """1.3.1: la opción «Usar» (Automático / Tarjeta / Procesador) puede cambiar entre imágenes."""
        with self.lock:
            if flag != self.cpu_only:
                self.cpu_only = flag
                self._gfp = None  # se vuelve a cargar con el nuevo dispositivo

    @staticmethod
    def looks_right(crop: Image.Image, restored: Image.Image) -> bool:
        """1.2.2: ¿la cara rehecha se parece a la original? (forma y tonos en chiquito).
        Una buena da r≈0.97–1.00 y diferencia ≈3; un «negativo» r≈−1; basura r≈0 y diferencia 50+."""
        ga = np.asarray(crop.convert("L").resize((64, 64), Image.Resampling.BOX), np.float32).ravel()
        gb = np.asarray(restored.convert("L").resize((64, 64), Image.Resampling.BOX), np.float32).ravel()
        if not np.isfinite(gb).all() or ga.std() < 1 or gb.std() < 1:
            return False
        r = float(np.corrcoef(ga, gb)[0, 1])
        ca = np.asarray(crop.convert("RGB").resize((16, 16), Image.Resampling.BOX), np.float32)
        cb = np.asarray(restored.convert("RGB").resize((16, 16), Image.Resampling.BOX), np.float32)
        return r >= 0.75 and float(np.abs(ca - cb).mean()) <= 25

    def restore_checked(self, crop: Image.Image) -> Image.Image | None:
        """Rehace una cara y revisa que esté bien. Si con la tarjeta sale mal, se pasa al procesador (y se recuerda).
        Si ni así, None: esa cara se deja como estaba."""
        restored = self.restore_crop(crop)
        if self.looks_right(crop, restored):
            return restored
        if self.device == "gpu":
            self.log("Caras: la tarjeta de video las rehace mal; sigo con el procesador (y lo recuerdo).")
            self._gfp = self._session(self.gfpgan_path, gpu=False)
            self.cpu_only = True
            with contextlib.suppress(Exception):
                self.on_cpu_fallback()
            restored = self.restore_crop(crop)
            if self.looks_right(crop, restored):
                return restored
        self.log("Caras: una cara no salió bien; se deja como estaba.")
        return None

    def restore_crop(self, crop: Image.Image) -> Image.Image:
        x = (np.asarray(crop.convert("RGB"), dtype=np.float32) / 255.0 - 0.5) / 0.5
        x = np.ascontiguousarray(x.transpose(2, 0, 1)[None])
        y = self._gfp.run(None, {"input": x})[0][0]
        y = np.clip((y.transpose(1, 2, 0) + 1) / 2, 0, 1)
        return Image.fromarray((y * 255.0 + 0.5).astype(np.uint8), "RGB")

    def enhance(self, original: Image.Image, upscaled: Image.Image, progress: Callable[[float], None] = lambda p: None,
                weight: float = 1.0) -> int:
        """Rehace las caras de «original» y las pega en «upscaled» (que se modifica). Regresa cuántas.
        «weight» (1.6.0): qué tanto de GFPGAN (1 = todo). En fotos viejas muy borrosas, GFPGAN puede «inventar» otra
        cara; mezclarla con la original la deja nítida pero parecida a la persona."""
        with self.lock:
            faces = self.detect(original)
            if not faces:
                return 0
            self._load()
            scale = upscaled.width / original.width
            src = original.convert("RGB")
            done = 0
            mask512 = Image.new("L", (512, 512), 0)
            # máscara con orilla suave (en el espacio de la cara de 512)
            mask512.paste(255, (24, 24, 488, 488))
            mask512 = mask512.filter(ImageFilter.GaussianBlur(14))
            for n, face in enumerate(faces):
                m = similarity(face["points"], TEMPLATE_512)        # original → cara 512
                crop = warp(src, invert(m), (512, 512))              # cada punto de la cara toma su color en la original
                restored = self.restore_checked(crop)
                if restored is None:
                    progress((n + 1) / len(faces))
                    continue
                if weight < 1:
                    restored = Image.blend(crop.convert("RGB"), restored, max(0.0, weight))
                # cara 512 → imagen agrandada: (x,y) agrandada = scale · inv(m) · cara
                inv = invert(m) * scale
                corners = np.array([[0, 0, 1], [512, 0, 1], [0, 512, 1], [512, 512, 1]], np.float64) @ inv.T
                x0, y0 = np.floor(corners.min(0)).astype(int)
                x1, y1 = np.ceil(corners.max(0)).astype(int)
                x0, y0 = max(0, x0), max(0, y0)
                x1, y1 = min(upscaled.width, x1), min(upscaled.height, y1)
                if x1 - x0 < 2 or y1 - y0 < 2:
                    continue
                # para cada punto del recuadro en la agrandada: dónde cae en la cara 512
                fwd = np.vstack([m, [0, 0, 1]]) @ np.array([[1 / scale, 0, x0 / scale], [0, 1 / scale, y0 / scale], [0, 0, 1]])
                box = (x1 - x0, y1 - y0)
                face_img = warp(restored, fwd[:2], box)
                face_mask = warp(mask512, fwd[:2], box, fill=0)
                region = upscaled.crop((x0, y0, x1, y1))
                region.paste(face_img if region.mode == "RGB" else face_img.convert(region.mode), (0, 0), face_mask)
                upscaled.paste(region, (x0, y0))
                done += 1
                progress((n + 1) / len(faces))
            return done
