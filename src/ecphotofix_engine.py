"""EC-PhotoFix — el motor: mejora una imagen con Real-ESRGAN (versión ncnn-Vulkan, ya compilada).

- Funciona con cualquier tarjeta de video (NVIDIA, AMD, Intel, también las integradas) sin Python ni CUDA.
- Procesa por pedazos (tiles) para no agotar la memoria de video. Si falla, reintenta con pedazos
  más chicos y, al final, con el procesador (más lento, pero funciona).
- La transparencia (canal alfa) se agranda aparte, para que los logos PNG la conserven.
- Nunca toca el archivo original: trabaja con copias y guarda con otro nombre.
"""

from __future__ import annotations

import contextlib
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from PIL import Image, ImageChops, ImageFilter, ImageOps

with contextlib.suppress(ImportError):  # fotos de iPhone (.heic); si no está, esas no se abren
    import pillow_heif  # type: ignore[import-not-found]

    pillow_heif.register_heif_opener()

IS_WINDOWS = os.name == "nt"
Image.MAX_IMAGE_PIXELS = 200_000_000  # bastante para 8192×8192 con margen, sin abrir «bombas» de imagen

# Tipos de imagen (lo que ve la persona) → modelo de Real-ESRGAN
KINDS = ("photo", "person", "old", "art")  # 1.2.0 «person» = foto + caras; 1.6.0 «old» = foto vieja (rayones, color, caras)
MODEL_PHOTO = "realesrgan-x4plus"            # fotos (también quita los «cuadritos» de los JPG de WhatsApp)
MODEL_ART = "realesrgan-x4plus-anime"         # logos y dibujos: orillas limpias, colores parejos
MODEL_ART_X2 = "realesr-animevideov3-x2"      # dibujos a x2 directo (más rápido, sin pasar por x4)

# 1.4.0: todo lo que Pillow (y pillow-heif para iPhone) sabe leer
INPUT_EXTS = (".jpg", ".jpeg", ".jfif", ".jpe", ".png", ".webp", ".avif", ".heic", ".heif", ".bmp", ".dib", ".tif", ".tiff",
              ".gif", ".ico", ".tga", ".jp2", ".j2k", ".jpf", ".jpx", ".psd", ".pcx", ".ppm", ".pgm", ".pbm", ".pnm",
              ".qoi", ".dds", ".sgi", ".rgb")
FORMATS = {"png": ".png", "jpg": ".jpg", "webp": ".webp"}

MAX_OUT_SIDE = 8192     # el lado largo del resultado (más grande ya no cabe bien en memoria de una PC común)
MAX_WORK_SIDE = 12288   # el lado largo del paso intermedio a x4 (cuando se pide x2 con el modelo de fotos)
MAX_INPUT_BYTES = 80 * 1024 * 1024


class EngineError(RuntimeError):
    """Un error que se le puede mostrar a la persona tal cual (en español; la ventana lo traduce)."""


# ---------------------------------------------------------------------------
# Dónde está Real-ESRGAN
# ---------------------------------------------------------------------------
def find_realesrgan(root: Path) -> Path | None:
    override = os.environ.get("ECPF_REALESRGAN")
    if override:
        return Path(override) if Path(override).is_file() else None
    name = "realesrgan-ncnn-vulkan.exe" if IS_WINDOWS else "realesrgan-ncnn-vulkan"
    for folder in (root / "bin", root.parent / "bin"):
        if (folder / name).is_file():
            return folder / name
    found = shutil.which(name)
    return Path(found) if found else None


def models_dir(exe: Path) -> Path:
    override = os.environ.get("ECPF_MODELS")
    return Path(override) if override else exe.parent / "models"


# ---------------------------------------------------------------------------
# Abrir y reconocer
# ---------------------------------------------------------------------------
def open_image(path: Path) -> Image.Image:
    """Abrir una imagen ya girada como se ve en el celular (EXIF) y en RGB o RGBA."""
    try:
        with Image.open(path) as im:
            im.seek(0)  # GIF animado / TIFF de varias páginas: solo la primera
            im = ImageOps.exif_transpose(im)
            has_alpha = im.mode in ("RGBA", "LA", "PA") or (im.mode == "P" and "transparency" in im.info)
            return im.convert("RGBA" if has_alpha else "RGB")
    except Image.DecompressionBombError as exc:
        raise EngineError("La imagen es demasiado grande para abrirla.") from exc
    except (OSError, ValueError, SyntaxError) as exc:
        raise EngineError("No pude abrir esa imagen. Prueba con JPG, PNG o WebP.") from exc


def has_real_alpha(im: Image.Image) -> bool:
    if im.mode != "RGBA":
        return False
    lo, _hi = im.getchannel("A").getextrema()
    return lo < 250


def detect_kind(im: Image.Image) -> str:
    """¿Foto o logo/dibujo? Se mira la textura, no los colores (así no se confunden las fotos en
    blanco y negro ni las que tienen mucho fondo liso).

    En una versión de 320 px se compara cada punto con su vecino (en brillo):
    - un logo o dibujo es casi todo liso (cambios de 0 a 3) y casi no tiene cambios suaves;
    - una foto, aunque sea en blanco y negro o tenga fondo blanco, tiene textura: muchos cambios suaves (4 a 39).
    En un PNG transparente solo cuenta la parte que se ve. Si hay duda, es «foto»
    (un dibujo tratado como foto queda bien; una foto tratada como dibujo queda de caricatura).
    """
    small = im.copy()
    small.thumbnail((320, 320), Image.Resampling.LANCZOS)
    mask = None
    if small.mode == "RGBA" and has_real_alpha(small):
        # solo lo que se ve, sin la orilla (la orilla con el fondo transparente no es textura)
        mask = small.getchannel("A").point(lambda a: 255 if a >= 250 else 0).filter(ImageFilter.MinFilter(5))
    lum = small.convert("L")
    diff = ImageChops.lighter(ImageChops.difference(lum, ImageChops.offset(lum, 1, 0)),
                              ImageChops.difference(lum, ImageChops.offset(lum, 0, 1)))
    hist = diff.histogram(mask=mask)
    total = sum(hist)
    if total < 0.03 * small.width * small.height:
        return "art"  # casi todo transparente: un ícono o un trazo
    flat = sum(hist[:4]) / total
    soft = sum(hist[4:40]) / total
    return "art" if flat >= 0.75 and soft <= 0.2 else "photo"


def allowed_scales(width: int, height: int, kind: str) -> list[int]:
    """Qué escalas caben en memoria para esta imagen (de mayor a menor)."""
    side = max(width, height)
    out = []
    if side * 4 <= MAX_OUT_SIDE:
        out.append(4)
    work_x2 = side * 2 if kind == "art" else side * 4  # el modelo de fotos solo sabe x4: se agranda x4 y luego se reduce
    if side * 2 <= MAX_OUT_SIDE and work_x2 <= MAX_WORK_SIDE:
        out.append(2)
    return out


def auto_scale(width: int, height: int, kind: str) -> int:
    """x4 si la imagen es chica, x2 si ya es mediana. 0 = demasiado grande."""
    scales = allowed_scales(width, height, kind)
    if not scales:
        return 0
    return scales[0] if max(width, height) <= 1200 else scales[-1]


def plan(kind: str, scale: int) -> tuple[str, int]:
    """(modelo, escala que se le pide a Real-ESRGAN)."""
    if kind == "art":
        return (MODEL_ART_X2, 2) if scale == 2 else (MODEL_ART, 4)
    return MODEL_PHOTO, 4


# ---------------------------------------------------------------------------
# Correr Real-ESRGAN
# ---------------------------------------------------------------------------
@dataclass
class Job:
    """Un trabajo en marcha (para poder cancelarlo y saber cuánto lleva)."""

    percent: float = 0.0
    stage: str = ""
    cancelled: bool = False
    proc: subprocess.Popen | None = None
    device: str = ""  # "gpu" o "cpu": con qué se hizo
    faces: int = 0    # 1.2.0: cuántas caras se rehicieron (-1 = fallaron)
    attempt: int = 0          # 1.2.1: en qué intento va (1 = el primero de esta imagen)
    attempts_total: int = 0
    attempt_used: int = -1    # cuál de ATTEMPTS funcionó (para recordarlo)

    def cancel(self) -> None:
        self.cancelled = True
        if self.proc and self.proc.poll() is None:
            with contextlib.suppress(OSError):
                self.proc.kill()


PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)%")


def _no_window() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if IS_WINDOWS else 0


def _dark_share(path: Path) -> tuple[float, float]:
    """(qué parte de la imagen es casi negra, brillo promedio), en una versión chiquita."""
    with Image.open(path) as im:
        im = im.convert("L")
        im.thumbnail((256, 256))
        hist = im.histogram()
    total = max(1, sum(hist))
    return sum(hist[:8]) / total, sum(i * n for i, n in enumerate(hist)) / total


def broken_output(src: Path, dst: Path) -> bool:
    """¿Real-ESRGAN entregó negro (todo o a pedazos) donde el original no lo es?"""
    try:
        dark_in, mean_in = _dark_share(src)
        dark_out, mean_out = _dark_share(dst)
    except (OSError, ValueError):
        return True
    return dark_out - dark_in > 0.2 or (mean_in > 16 and mean_out < mean_in * 0.35)


# Intentos, del más rápido al más seguro: tarjeta con pedazos automáticos → medianos → chicos → procesador.
# 1.2.1: la app recuerda cuál funcionó en esta PC (ajuste «gpu_attempt») y las siguientes empiezan ahí.
ATTEMPTS = ([], ["-t", "128"], ["-t", "64"], ["cpu"])
# 1.3.0: el último intento ya NO es «-g -1» (esta versión de realesrgan-ncnn-vulkan no sabe usar el procesador):
# es onnxruntime en el procesador, en precisión completa, con los Real-ESRGAN compactos (convert_upscalers.py).
CPU_MODELS = {"photo": "realesr-general-x4v3.onnx", "art": "realesr-animevideov3.onnx"}
CPU_TILE, CPU_PAD = 192, 12
_CPU_SESSIONS: dict = {}


def cpu_models_dir(exe: Path) -> Path:
    override = os.environ.get("ECPF_CPU_MODELS")
    return Path(override) if override else exe.parent / "models-cpu"


def run_cpu(exe: Path, src: Path, dst: Path, model: str, job: Job, log: Callable[[str], None]) -> bool:
    """Agranda x4 con el procesador (onnxruntime, por pedazos con margen). False si faltan los modelos o falla."""
    try:
        import numpy as np
        import onnxruntime as ort
    except ImportError:
        log("Procesador: falta onnxruntime")
        return False
    name = CPU_MODELS["art" if "anime" in model else "photo"]
    path = cpu_models_dir(exe) / name
    if not path.is_file():
        log(f"Procesador: falta el modelo {path}")
        return False
    sess = _CPU_SESSIONS.get(path)
    if sess is None:
        opts = ort.SessionOptions()
        opts.log_severity_level = 3
        sess = _CPU_SESSIONS[path] = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
    with Image.open(src) as im:
        img = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    h, w = img.shape[:2]
    out = np.zeros((h * 4, w * 4, 3), dtype=np.uint8)
    tiles = [(y, x) for y in range(0, h, CPU_TILE) for x in range(0, w, CPU_TILE)]
    for n, (y, x) in enumerate(tiles):
        if job.cancelled:
            return False
        y1, x1 = min(h, y + CPU_TILE), min(w, x + CPU_TILE)
        py0, px0 = max(0, y - CPU_PAD), max(0, x - CPU_PAD)
        py1, px1 = min(h, y1 + CPU_PAD), min(w, x1 + CPU_PAD)
        piece = np.ascontiguousarray(img[py0:py1, px0:px1].transpose(2, 0, 1)[None])
        res = sess.run(None, {"input": piece})[0][0].transpose(1, 2, 0)
        oy, ox = (y - py0) * 4, (x - px0) * 4
        res = res[oy:oy + (y1 - y) * 4, ox:ox + (x1 - x) * 4]
        out[y * 4:y1 * 4, x * 4:x1 * 4] = (np.clip(res, 0, 1) * 255.0 + 0.5).astype(np.uint8)
        job.percent = (n + 1) * 100.0 / len(tiles)
    Image.fromarray(out, "RGB").save(dst, compress_level=1)
    log(f"Procesador: {name}, {len(tiles)} pedazos")
    return True


VK_DEVICE: int | None = None  # 3.9.0: número de la tarjeta para Vulkan (-g); None = la que elija Real-ESRGAN (prefiere la dedicada)
VK_SEEN: dict[str, int] = {}  # nombre → número, según lo que imprime Real-ESRGAN al arrancar
VK_LINE = re.compile(r"^\[(\d+) (.+?)\]\s+queue")


def vk_learn(line: str) -> None:
    m = VK_LINE.match(line)
    if m:
        VK_SEEN[m.group(2).strip()] = int(m.group(1))


def vk_probe(exe: Path, log: Callable[[str], None]) -> dict[str, int]:
    """Corre Real-ESRGAN con una imagen de 8×8 para saber cómo numera las tarjetas (se hace una vez)."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "a.png", Path(tmp) / "b.png"
        Image.new("RGB", (8, 8), (128, 128, 128)).save(src)
        with contextlib.suppress(OSError, subprocess.SubprocessError):
            out = subprocess.run([str(exe), "-i", str(src), "-o", str(dst), "-n", MODEL_ART_X2, "-s", "2",
                                  "-m", str(models_dir(exe)), "-f", "png"], capture_output=True, timeout=60,
                                 cwd=str(exe.parent), creationflags=_no_window())
            for raw in out.stderr.splitlines():
                vk_learn(raw.decode("utf-8", "replace").strip())
    log("Tarjetas para Real-ESRGAN: " + (", ".join(f"{i}={n}" for n, i in VK_SEEN.items()) or "ninguna"))
    return dict(VK_SEEN)


def vk_index(name: str, seen: dict[str, int]) -> int | None:
    """El número de Vulkan de la tarjeta que en Windows se llama «name» (los nombres casi siempre coinciden)."""
    norm = lambda x: re.sub(r"[^a-z0-9]", "", x.lower())  # noqa: E731
    for n, i in seen.items():
        if norm(n) == norm(name):
            return i
    for brand in ("nvidia", "radeon", "intel", "arc"):
        if brand in norm(name):
            hits = [i for n, i in seen.items() if brand in norm(n)]
            if len(hits) == 1:
                return hits[0]
    return None


def run_realesrgan(exe: Path, src: Path, dst: Path, model: str, scale: int, job: Job,
                   log: Callable[[str], None], attempts: list[list[str]] | tuple | None = None, start: int = 0) -> int:
    """Corre Real-ESRGAN empezando en el intento «start». Regresa el número del intento que funcionó."""
    attempts = list(attempts or ATTEMPTS)
    start = max(0, min(start, len(attempts) - 1))
    job.attempts_total = len(attempts) - start
    last_error = ""
    for n, extra in enumerate(attempts):
        if n < start:
            continue
        job.attempt = n - start + 1
        if job.cancelled:
            raise EngineError("Cancelado.")
        with contextlib.suppress(OSError):
            dst.unlink()
        if extra == ["cpu"]:
            job.device, job.percent = "cpu", 0.0
            log("Procesador (onnxruntime): intento " + str(n + 1))
            try:
                ok = run_cpu(exe, src, dst, model, job, log)
            except Exception as exc:  # noqa: BLE001
                log(f"Procesador falló: {exc!r}")
                ok = False
            if job.cancelled:
                raise EngineError("Cancelado.")
            if ok and not broken_output(src, dst):
                job.attempt_used = n
                return n
            last_error = "el procesador no pudo"
            log(f"Real-ESRGAN intento {n + 1} falló: {last_error}")
            continue
        cmd = [str(exe), "-i", str(src), "-o", str(dst), "-n", model, "-s", str(scale), "-m", str(models_dir(exe)),
               "-f", "png", *extra] + (["-g", str(VK_DEVICE)] if VK_DEVICE is not None else [])
        job.device = "gpu"
        job.percent = 0.0
        log("Real-ESRGAN: " + " ".join(cmd[1:]))
        tail: list[str] = []
        info: list[str] = []
        try:
            job.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, cwd=str(exe.parent),
                                        creationflags=_no_window())
        except OSError as exc:
            raise EngineError("No pude abrir el programa que mejora las imágenes. Reinstala EC-PhotoFix.") from exc
        assert job.proc.stderr is not None
        for raw in iter(job.proc.stderr.readline, b""):
            line = raw.decode("utf-8", "replace").strip()
            vk_learn(line)
            m = PERCENT_RE.fullmatch(line)
            if m:
                job.percent = min(100.0, float(m.group(1)))
            elif line:
                tail = (tail + [line])[-8:]
                if len(info) < 4:
                    info.append(line)  # qué tarjeta usó (p. ej. «[0 Intel(R) UHD Graphics]  queueC=…»)
        code = job.proc.wait()
        job.proc = None
        if job.cancelled:
            raise EngineError("Cancelado.")
        if info:
            log("Real-ESRGAN dice: " + " | ".join(info))
        if code == 0 and dst.is_file() and dst.stat().st_size > 0:
            # 1.0.2: con algunas tarjetas sale todo (o parte) en negro sin avisar: eso también es un intento fallido
            if not broken_output(src, dst):
                job.attempt_used = n
                return n
            tail = ["el resultado salió negro"]
        last_error = " | ".join(tail) or f"código {code}"
        log(f"Real-ESRGAN intento {n + 1} falló: {last_error}")
    raise EngineError("Tu tarjeta de video no pudo con esta imagen y tampoco el procesador. Prueba con una imagen más chica o con x2.")


# ---------------------------------------------------------------------------
# Mejorar una imagen completa
# ---------------------------------------------------------------------------
def enhance(exe: Path, src: Path, work: Path, kind: str, scale: int, job: Job, log: Callable[[str], None],
            faces=None, base: Path | None = None, start: int = 0, old=None) -> Path:
    """Mejora «src» y deja el resultado en «work/resultado.png». Regresa esa ruta.

    También deja «work/base.png» (lo de Real-ESRGAN, sin caras rehechas): si luego solo se cambia entre
    Foto y Persona, se pasa como «base» y ya no se vuelve a correr Real-ESRGAN.
    «faces» (FaceRestorer) rehace las caras cuando el tipo es «person»; job.faces dice cuántas.
    """
    if kind not in KINDS:
        raise EngineError("Tipo de imagen desconocido.")
    work.mkdir(parents=True, exist_ok=True)
    job.stage = "prepare"
    job.faces = 0
    im = open_image(src)
    if scale not in allowed_scales(im.width, im.height, kind):
        raise EngineError("Esta imagen ya es muy grande para agrandarla tanto. Prueba con x2.")
    if base is not None and base.is_file():
        with Image.open(base) as b:
            out = b.copy()
        return _finish(out, im, work, kind, job, log, faces)
    alpha = im.getchannel("A") if has_real_alpha(im) else None
    rgb_in = work / "entrada.png"
    rgb = im.convert("RGB")
    if kind == "old" and old is not None:
        # 1.6.0: primero quitar rayones/polvo y recuperar el color (a su tamaño original); luego se agranda eso
        job.stage, job.percent = "old", 0.0
        try:
            rgb, _damage = old.restore(rgb, lambda p: setattr(job, "percent", p * 100))
            im = rgb if alpha is None else Image.merge("RGBA", (*rgb.split(), alpha))
        except Exception as exc:  # noqa: BLE001 — si falla, se sigue como foto normal
            log(f"Foto vieja: no se pudo restaurar: {exc!r}")
        job.stage = "enhance"
    rgb.save(rgb_in, optimize=False, compress_level=1)
    model, model_scale = plan(kind, scale)
    raw_out = work / "salida-modelo.png"
    job.stage = "enhance"
    run_realesrgan(exe, rgb_in, raw_out, model, model_scale, job, log, start=start)
    job.stage = "finish"
    target = (im.width * scale, im.height * scale)
    with Image.open(raw_out) as out:
        out = out.convert("RGB")
        if out.size != target:
            out = out.resize(target, Image.Resampling.LANCZOS)
        if alpha is not None:
            out.putalpha(alpha.resize(target, Image.Resampling.LANCZOS))
    out.save(work / "base.png", compress_level=1)
    with contextlib.suppress(OSError):
        rgb_in.unlink()
        raw_out.unlink()
    return _finish(out, im, work, kind, job, log, faces)


def _finish(out: Image.Image, im: Image.Image, work: Path, kind: str, job: Job, log: Callable[[str], None], faces) -> Path:
    """Caras (si es «person») y guardar el resultado."""
    if kind in ("person", "old") and faces is not None:
        job.stage, job.percent = "faces", 0.0
        alpha = out.getchannel("A") if out.mode == "RGBA" else None
        rgb = out.convert("RGB")
        try:
            weight = FACE_WEIGHT.get(kind, 1.0)
            job.faces = faces.enhance(im.convert("RGB"), rgb, lambda p: setattr(job, "percent", p * 100), weight=weight)
        except Exception as exc:  # noqa: BLE001 — si las caras fallan, se entrega lo de Real-ESRGAN
            log(f"Caras: no se pudieron rehacer: {exc!r}")
            job.faces = -1
        if alpha is not None:
            rgb.putalpha(alpha)
        out = rgb
    job.stage = "finish"
    result = work / "resultado.png"
    out.save(result, compress_level=3)
    job.percent = 100.0
    return result


# ---------------------------------------------------------------------------
# Guardar (nunca sobrescribir)
# ---------------------------------------------------------------------------
SUFFIX = {"es": "mejorada", "en": "enhanced", "pt": "melhorada", "zh": "enhanced"}


def unique_path(folder: Path, stem: str, ext: str) -> Path:
    target = folder / f"{stem}{ext}"
    n = 2
    while target.exists():
        target = folder / f"{stem}-{n}{ext}"
        n += 1
    return target


DEFAULT_STRENGTH = {"photo": 75, "person": 85, "old": 90, "art": 100}
# 1.6.0: en fotos viejas la cara rehecha se mezcla con la original (si no, GFPGAN puede «inventar» a otra persona)
FACE_WEIGHT = {"person": 1.0, "old": 0.55}


def blend_strength(result: Image.Image, original: Path | None, strength: int) -> Image.Image:
    """1.1.0 Intensidad: mezcla el resultado con el original agrandado normal (Lanczos).
    100 = solo el resultado; menos = más natural (en caras chiquitas quita lo de «pintura»)."""
    strength = max(0, min(100, int(strength)))
    if strength >= 100 or original is None:
        return result
    base = open_image(original).resize(result.size, Image.Resampling.LANCZOS)
    alpha = result.getchannel("A") if result.mode == "RGBA" else None
    mixed = Image.blend(base.convert("RGB"), result.convert("RGB"), strength / 100)
    if alpha is not None:
        mixed.putalpha(alpha)
    return mixed


def save_result(result: Path, folder: Path, original_name: str, fmt: str, lang: str = "es",
                original: Path | None = None, strength: int = 100, background: tuple | None = None) -> Path:
    """Guarda junto con un nombre nuevo («foto-mejorada.png»). Si ya existe, «foto-mejorada-2.png». Nunca sobrescribe.
    «background» (1.5.0) = (máscara, fondo viejo, fondo nuevo) para quitar el fondo al guardar."""
    ext = FORMATS.get(fmt, ".png")
    if background is not None and background[2] == "transparent" and ext == ".jpg":
        ext = ".png"  # JPG no tiene transparencia: con el fondo transparente se guarda en PNG
    stem = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", Path(original_name).stem).strip(" .") or "imagen"
    folder.mkdir(parents=True, exist_ok=True)
    target = unique_path(folder, f"{stem}-{SUFFIX.get(lang, 'mejorada')}", ext)
    with Image.open(result) as im:
        im = blend_strength(im, original, strength)
        if background is not None:
            import ecphotofix_background as bgmod

            im = bgmod.apply(im, background[0], background[1], background[2])
        if ext == ".jpg":
            if im.mode == "RGBA":  # JPG no tiene transparencia: fondo blanco
                bg = Image.new("RGB", im.size, "white")
                bg.paste(im, mask=im.getchannel("A"))
                im = bg
            im.convert("RGB").save(target, quality=95, subsampling=0)
        elif ext == ".webp":
            im.save(target, quality=95, method=4)
        else:
            im.save(target, compress_level=6)
    return target


def thumbnail(src: Path, dst: Path, size: int = 320) -> None:
    im = open_image(src)
    im.thumbnail((size, size), Image.Resampling.LANCZOS)
    im.save(dst)


if __name__ == "__main__":  # prueba manual: python ecphotofix_engine.py foto.jpg
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    exe = find_realesrgan(root)
    print("Real-ESRGAN:", exe)
    for arg in sys.argv[1:]:
        img = open_image(Path(arg))
        print(arg, img.size, detect_kind(img), allowed_scales(img.width, img.height, detect_kind(img)))
