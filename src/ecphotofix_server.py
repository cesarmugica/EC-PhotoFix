"""EC-PhotoFix — mejora tus imágenes con un clic (gratis, 100 % en tu PC).

Servidor local (solo 127.0.0.1) + la ventana (HTML) abierta en Edge en modo app.
- «/»               la ventana.
- «/api/…»          lo que pide la ventana (agregar imágenes, mejorar, guardar…).
- «/img/<id>/…»     la imagen original, la mejorada y su miniatura.
"""

from __future__ import annotations

import argparse
import contextlib
import ipaddress
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

APP_VERSION = "3.9.0"
APP_NAME = "EC-PhotoFix"
DEFAULT_PORT = 8797  # EC-Cam 8790 · EC-Tube 8791 · EC-Voice 8793 · EC-Tok 8795

try:  # lo genera windows/build.ps1
    from ecphotofix_build import BUILD_DATE  # type: ignore[import-not-found]
except ImportError:
    BUILD_DATE = ""

import ecphotofix_engine as engine  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
APP_DIR = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else ROOT
WEB_ROOT = ROOT / "web"
LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]", "::1"}
IS_WINDOWS = os.name == "nt"
LANGS = ("es", "en", "pt", "zh")
IDLE_EXIT_SECONDS = 45


def app_home() -> Path:
    override = os.environ.get("ECPF_HOME")
    if override:
        return Path(override)
    if IS_WINDOWS:
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        return (Path(base) if base else Path.home() / "AppData" / "Local") / APP_NAME
    return Path.home() / ".local" / "state" / "ecphotofix"


HOME = app_home()
WORK = HOME / "trabajo"  # copias temporales de EC-PhotoFix (nunca los archivos de la persona)


def _setup_logging() -> None:
    if sys.stdout is not None and not getattr(sys, "frozen", False):
        return
    log_dir = HOME / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "ecphotofix.log"
    with contextlib.suppress(OSError):
        if log_path.exists() and log_path.stat().st_size > 2 * 1024 * 1024:
            log_path.replace(log_dir / "ecphotofix.old.log")
    stream = open(log_path, "a", encoding="utf-8", buffering=1)  # noqa: SIM115
    sys.stdout = sys.stderr = stream


_setup_logging()


def log(message: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), message, flush=True)


def _no_window_flags() -> int:
    return getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000) if IS_WINDOWS else 0


# ---------------------------------------------------------------------------
# Ajustes
# ---------------------------------------------------------------------------
CONFIG_PATH = HOME / "config.json"
CONFIG_LOCK = threading.Lock()
DEFAULT_CONFIG = {"ui_language": "", "format": "png", "gpu_attempt": 0, "faces_cpu": False, "device": "auto", "prefer_gpu": False,
                  "gpu_name": "",  # 3.9.0: cuál tarjeta (vacío = la mejor: la dedicada si hay)
                  "vk_gpus": {}}   # cómo numera Real-ESRGAN (Vulkan) las tarjetas: nombre → número (se aprende)
# 3.8.1: «↺ Restablecer ajustes» regresa estos a como vienen. NO toca el idioma ni lo que esta PC ya aprendió
# (gpu_attempt, faces_cpu): eso solo cambia hacia lo más seguro y evita volver a probar lo que ya falló.
RESET_KEYS = ("format", "device", "prefer_gpu", "gpu_name")
DEVICES = ("auto", "gpu", "cpu")  # 1.3.1: «Usar»: Automático (aprende) / Tarjeta de video / Procesador  # gpu_attempt: 1.2.1, ver engine.ATTEMPTS


def _installer_language() -> str:
    """El idioma que eligió la persona en el instalador (lo deja en language.txt)."""
    with contextlib.suppress(OSError):
        lang = (HOME / "language.txt").read_text(encoding="utf-8").strip()[:2]
        if lang in LANGS:
            return lang
    return "es"


def load_config() -> dict:
    cfg = dict(DEFAULT_CONFIG)
    with contextlib.suppress(OSError, ValueError):
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            cfg.update({k: data[k] for k in DEFAULT_CONFIG if k in data})
    if cfg["ui_language"] not in LANGS:
        cfg["ui_language"] = _installer_language()
    if cfg["format"] not in engine.FORMATS:
        cfg["format"] = "png"
    if not isinstance(cfg["gpu_attempt"], int) or not 0 <= cfg["gpu_attempt"] < len(engine.ATTEMPTS):
        cfg["gpu_attempt"] = 0
    cfg["faces_cpu"] = cfg.get("faces_cpu") is True
    cfg["prefer_gpu"] = cfg.get("prefer_gpu") is True
    if cfg["device"] not in DEVICES:
        cfg["device"] = "auto"
    if not isinstance(cfg.get("gpu_name"), str):
        cfg["gpu_name"] = ""
    if not isinstance(cfg.get("vk_gpus"), dict):
        cfg["vk_gpus"] = {}
    return cfg


def save_config() -> None:
    with CONFIG_LOCK:
        HOME.mkdir(parents=True, exist_ok=True)
        tmp = CONFIG_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(CONFIG, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(CONFIG_PATH)


CONFIG = load_config()


def ui_lang() -> str:
    return CONFIG.get("ui_language") or "es"


# ---------------------------------------------------------------------------
# Imágenes de esta sesión
# ---------------------------------------------------------------------------
IMAGES: dict[str, dict] = {}
ORDER: list[str] = []
LOCK = threading.RLock()
QUEUE: list[str] = []
QUEUE_EVENT = threading.Event()
JOBS: dict[str, engine.Job] = {}
EXE = engine.find_realesrgan(APP_DIR) or engine.find_realesrgan(ROOT)
MAX_IMAGES = 60


def faces_cpu_wanted() -> bool:
    mode = CONFIG.get("device", "auto")
    return mode == "cpu" or (mode == "auto" and CONFIG.get("faces_cpu") is True)


def start_attempt() -> int:
    """En qué intento empezar según «Usar»: Procesador → directo; Tarjeta → siempre la tarjeta primero; Automático → lo aprendido."""
    mode = CONFIG.get("device", "auto")
    if mode == "cpu":
        return len(engine.ATTEMPTS) - 1
    return 0 if mode == "gpu" else CONFIG.get("gpu_attempt", 0)


def _load_faces():
    """1.2.0: el que rehace caras (GFPGAN), si sus modelos vienen en el programa. Si algo falla, la app sigue sin él."""
    try:
        import ecphotofix_faces as faces

        found = faces.find_models(APP_DIR / "bin" / "models-caras", ROOT / "bin" / "models-caras", HOME / "modelos-caras")
        if not found:
            log("Caras: no están los modelos (el tipo «Persona» no aparece).")
            return None
        def remember_cpu() -> None:  # 1.2.2: la tarjeta de esta PC rehace mal las caras (solo se aprende en Automático)
            if CONFIG.get("device") == "auto":
                CONFIG["faces_cpu"] = True
                save_config()

        return faces.FaceRestorer(found[0], found[1], log, cpu_only=faces_cpu_wanted(), on_cpu_fallback=remember_cpu)
    except Exception as exc:  # noqa: BLE001
        log(f"Caras: no se pudieron cargar: {exc!r}")
        return None


FACES = _load_faces()

# ---------- 1.5.0: quitar el fondo ----------
BG_DEFAULT = {"mode": "keep", "method": "auto", "tol": 50, "holes": False, "fill": "transparent"}


def _load_bg_ai():
    try:
        import ecphotofix_background as bgmod

        model = bgmod.find_model(APP_DIR / "bin" / "models-fondo", ROOT / "bin" / "models-fondo")
        if not model:
            log("Fondo: no está el modelo de IA (solo fondos lisos).")
            return None
        return bgmod.AIRemover(model, log)
    except Exception as exc:  # noqa: BLE001
        log(f"Fondo: no se pudo cargar la IA: {exc!r}")
        return None


BG_AI = _load_bg_ai()


def _load_old():
    """1.6.0: «Foto vieja» (detector de rayones + LaMa). Con que esté uno de los dos, el tipo aparece."""
    try:
        import ecphotofix_oldphoto as oldmod

        det, lama = oldmod.find_models(APP_DIR / "bin" / "models-vieja", ROOT / "bin" / "models-vieja")
        if not det and not lama:
            log("Foto vieja: no están los modelos (el tipo «Vieja» no aparece).")
            return None
        return oldmod.OldPhotoRestorer(det, lama, log)
    except Exception as exc:  # noqa: BLE001
        log(f"Foto vieja: no se pudo cargar: {exc!r}")
        return None


OLD = _load_old()


def gpu_wanted() -> bool:
    """3.8.1: ¿mandar a la tarjeta el fondo con IA, los rayones y el relleno? Solo si se pidió (y no «Procesador»)."""
    return CONFIG.get("prefer_gpu") is True and CONFIG.get("device") != "cpu"


def chosen_gpu():
    """3.9.0: la tarjeta a usar (la elegida por nombre; si no, o si ya no está, la mejor). None si no hay."""
    import ec_gpus

    return ec_gpus.resolve("gpu:" + CONFIG["gpu_name"] if CONFIG.get("gpu_name") else "auto")


def apply_gpu() -> None:
    """Que DirectML (caras, fondo, foto vieja) y Real-ESRGAN (Vulkan) usen la tarjeta elegida."""
    import ecphotofix_gpu as G

    gpu = chosen_gpu()
    new_id = gpu["index"] if gpu else None
    if new_id != G.DEVICE_ID:
        G.DEVICE_ID = new_id
        for part in (BG_AI, OLD):  # se vuelven a cargar con la nueva tarjeta
            if part is not None:
                with part.lock:
                    for attr in ("_sess", "_det", "_lama"):
                        if hasattr(part, attr):
                            setattr(part, attr, None)
        if FACES is not None:
            with FACES.lock:
                FACES._gfp = None
    engine.VK_DEVICE = engine.vk_index(gpu["name"], CONFIG.get("vk_gpus") or {}) if gpu else None


def learn_vk() -> None:
    """Guardar cómo numera Real-ESRGAN las tarjetas (lo imprime al arrancar) y volver a aplicar la elección."""
    seen = dict(engine.VK_SEEN)
    if seen and seen != CONFIG.get("vk_gpus"):
        CONFIG["vk_gpus"] = seen
        save_config()
        apply_gpu()


def apply_devices() -> None:
    apply_gpu()
    for part in (BG_AI, OLD):
        if part is not None:
            part.set_gpu(gpu_wanted())
    if FACES is not None:
        FACES.set_cpu_only(faces_cpu_wanted())


apply_devices()


def _probe_vk() -> None:
    """3.9.0: si hay más de una tarjeta, saber una vez cómo las numera Real-ESRGAN (para usar la elegida)."""
    import ec_gpus

    if EXE is not None and len(ec_gpus.list_gpus()) > 1 and not CONFIG.get("vk_gpus"):
        engine.vk_probe(EXE, log)
        learn_vk()


threading.Thread(target=_probe_vk, name="vk-probe", daemon=True).start()


def clean_bg(new: dict, old: dict) -> dict:
    """Ajustes de fondo válidos (lo que no venga o venga raro se queda como estaba)."""
    import ecphotofix_background as bgmod

    out = dict(old)
    if new.get("mode") in ("keep", "remove"):
        out["mode"] = new["mode"]
    if new.get("method") in bgmod.METHODS:
        out["method"] = new["method"]
    if isinstance(new.get("tol"), int) and not isinstance(new.get("tol"), bool):
        out["tol"] = max(0, min(100, new["tol"]))
    if isinstance(new.get("holes"), bool):
        out["holes"] = new["holes"]
    fill = new.get("fill")
    if fill in ("transparent", "white") or (isinstance(fill, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", fill)):
        out["fill"] = fill.lower()
    return out


def compute_bg(image_id: str) -> None:
    """Buscar el fondo (en otro hilo): guarda la máscara, el fondo viejo y una máscara para la vista previa."""
    import ecphotofix_background as bgmod

    with LOCK:
        item = IMAGES.get(image_id)
        if not item:
            return
        item["bg_version"] += 1
        version = item["bg_version"]
        item["bg_state"], item["bg_error"] = "working", ""
        settings, view = dict(item["bg"]), item["view"]
    try:
        img = engine.open_image(view)
        mask, old, used = bgmod.make_mask(img, settings["method"], settings["tol"], settings["holes"], BG_AI)
        folder = WORK / image_id / f"bg{version}"
        folder.mkdir(parents=True, exist_ok=True)
        mask.save(folder / "mask.png")
        old.save(folder / "old.png")
        preview = mask.copy()
        preview.thumbnail((2048, 2048), Image.Resampling.BILINEAR)
        rgba = Image.new("RGBA", preview.size, (255, 255, 255, 0))
        rgba.putalpha(preview)
        rgba.save(folder / "mask-vista.png")
        with LOCK:
            if image_id in IMAGES and item["bg_version"] == version:
                item.update(bg_state="ready", bg_used=used, bg_mask=str(folder / "mask.png"), bg_old=str(folder / "old.png"),
                            bg_preview=str(folder / "mask-vista.png"))
                if item["status"] == "saved":
                    item["status"] = "done"
        log(f"Fondo: {item['name']} ({used})")
    except Exception as exc:  # noqa: BLE001
        log(f"Fondo: no se pudo con {view}: {exc!r}")
        with LOCK:
            if image_id in IMAGES and item["bg_version"] == version:
                item["bg_state"] = "error"
                item["bg_error"] = str(exc) if isinstance(exc, RuntimeError) else "No pude quitar el fondo de esta imagen."


def set_background(image_id: str, new: dict) -> dict:
    with LOCK:
        item = IMAGES.get(image_id)
        if not item:
            raise engine.EngineError("No encontré esa imagen.")
        before = item["bg"]
        after = clean_bg(new, before)
        item["bg"] = after
        recompute = after["mode"] == "remove" and (
            item["bg_state"] in ("", "error") or any(after[k] != before[k] for k in ("method", "tol", "holes")))
        if after != before and item["status"] == "saved":
            item["status"] = "done"  # cambió cómo se va a guardar
    if recompute:
        threading.Thread(target=compute_bg, args=(image_id,), daemon=True).start()
    return item


def pictures_folder() -> Path:
    """Donde se guardan las imágenes que se arrastraron (no sabemos de qué carpeta venían): Imágenes\\EC-PhotoFix."""
    base = Path.home() / "Pictures"
    if IS_WINDOWS:
        with contextlib.suppress(Exception):
            import ctypes
            from ctypes import wintypes

            buf = ctypes.create_unicode_buffer(wintypes.MAX_PATH)
            if ctypes.windll.shell32.SHGetFolderPathW(None, 0x27, None, 0, buf) == 0 and buf.value:  # CSIDL_MYPICTURES
                base = Path(buf.value)
    return base / APP_NAME


def public_image(item: dict) -> dict:
    job = JOBS.get(item["id"])
    keys = ("id", "name", "width", "height", "kind", "auto_kind", "scale", "auto_scale", "scales", "status", "error",
            "saved_path", "saved_folder", "seconds", "device", "from_disk", "version", "strength", "faces", "faces_found",
            "bg", "bg_state", "bg_used", "bg_error", "bg_version", "retouches")
    out = {k: item.get(k) for k in keys}
    out["percent"] = round(job.percent, 1) if job and item["status"] == "working" else (100 if item.get("result") else 0)
    out["stage"] = job.stage if job and item["status"] == "working" else ""
    out["attempt"] = job.attempt if job and item["status"] == "working" else 0
    out["device_now"] = job.device if job and item["status"] == "working" else ""
    out["has_result"] = bool(item.get("result"))
    out["queue_pos"] = QUEUE.index(item["id"]) + 1 if item["id"] in QUEUE else 0
    return out


def add_image(data: bytes | None, name: str, original: Path | None = None) -> dict:
    """Agregar una imagen a la lista (copia de trabajo; el original nunca se toca)."""
    with LOCK:
        if len(ORDER) >= MAX_IMAGES:
            raise engine.EngineError("Ya tienes muchas imágenes en la lista. Quita algunas primero.")
    name = Path(name or "imagen").name[:120] or "imagen"
    ext = Path(name).suffix.lower()
    if ext not in engine.INPUT_EXTS:
        raise engine.EngineError("Ese archivo no es una imagen compatible (JPG, PNG, WebP, BMP, TIFF, HEIC…).")
    image_id = uuid.uuid4().hex[:12]
    folder = WORK / image_id
    folder.mkdir(parents=True, exist_ok=True)
    src = folder / f"original{ext}"
    try:
        if original is not None:
            if original.stat().st_size > engine.MAX_INPUT_BYTES:
                raise engine.EngineError("La imagen pesa más de 80 MB.")
            shutil.copyfile(original, src)
        else:
            src.write_bytes(data or b"")
        im = engine.open_image(src)
        kind = engine.detect_kind(im)
        faces_found = 0
        if kind == "photo" and FACES is not None:
            try:  # ¿tiene caras? → «Persona» (se rehacen con GFPGAN)
                faces_found = len(FACES.detect(im.convert("RGB")))
            except Exception as exc:  # noqa: BLE001
                log(f"Caras: no pude buscar caras en {name}: {exc!r}")
            if faces_found:
                kind = "person"
        # para la vista de «antes», siempre algo que el navegador sepa mostrar (HEIC, TIFF… no)
        view = folder / "vista.png"
        im.save(view, compress_level=1)
        engine.thumbnail(view, folder / "mini.png")
    except Exception:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    scale = engine.auto_scale(im.width, im.height, kind)
    item = {"id": image_id, "name": name, "src": src, "view": view, "width": im.width, "height": im.height,
            "kind": kind, "auto_kind": kind, "scale": scale, "auto_scale": scale, "strength": engine.DEFAULT_STRENGTH[kind],
            "scales": engine.allowed_scales(im.width, im.height, kind), "status": "ready" if scale else "too_big",
            "error": "" if scale else "Esta imagen ya es muy grande para agrandarla.",
            "original": str(original) if original else "", "from_disk": original is not None,
            "result": None, "saved_path": "", "saved_folder": "", "seconds": 0, "device": "", "version": 0,
            "faces_found": faces_found, "faces": 0, "base": None,
            "bg": dict(BG_DEFAULT), "bg_state": "", "bg_used": "", "bg_error": "", "bg_version": 0,
            "bg_mask": None, "bg_old": None, "bg_preview": None,
            "view_edit": str(view), "history": [], "retouches": 0}
    with LOCK:
        IMAGES[image_id] = item
        ORDER.append(image_id)
    log(f"Imagen agregada: {name} {im.width}×{im.height} ({kind}, x{scale})")
    return item


def set_options(image_id: str, kind: str | None, scale: int | None, strength: int | None = None) -> dict:
    with LOCK:
        item = IMAGES.get(image_id)
        if not item:
            raise engine.EngineError("No encontré esa imagen.")
        if isinstance(strength, int) and not isinstance(strength, bool) and kind is None and scale is None:
            # la intensidad solo cambia cómo se mezcla al guardar: no hay que volver a mejorar
            item["strength"] = max(0, min(100, strength))
            if item["status"] == "saved":
                item["status"] = "done"
            return item
        if item["status"] in ("queued", "working"):
            raise engine.EngineError("Espera a que termine de mejorarse.")
        if (kind == "person" and FACES is None) or (kind == "old" and OLD is None):
            kind = None  # sin sus modelos, ese tipo no existe
        same_base = {kind or item["kind"], item["kind"]} <= {"photo", "person"} and scale in (None, item["scale"])
        if not same_base:
            item["base"] = None  # cambió algo que necesita volver a pasar por Real-ESRGAN
        if kind in engine.KINDS and kind != item["kind"]:
            item["kind"] = kind
            item["strength"] = engine.DEFAULT_STRENGTH[kind]
            item["scales"] = engine.allowed_scales(item["width"], item["height"], kind)
            if item["scale"] not in item["scales"]:
                item["scale"] = item["scales"][0] if item["scales"] else 0
        if scale in item["scales"]:
            item["scale"] = scale
        if not item["scale"]:
            item["status"], item["error"] = "too_big", "Esta imagen ya es muy grande para agrandarla."
        elif item["status"] in ("done", "saved", "error", "too_big"):
            # cambió el tipo o la escala: el resultado anterior ya no corresponde
            item["status"], item["error"], item["result"] = "ready", "", None
            item["saved_path"] = item["saved_folder"] = ""
        return item


def enqueue(ids: list[str], again: bool = False) -> int:
    """Mandar a mejorar. «again» (botón ✨ Mejorar en una ya mejorada): rehacerla desde cero con los ajustes de ahora
    (por ejemplo otro «Usar»), sin reutilizar lo de Real-ESRGAN."""
    if EXE is None:
        raise engine.EngineError("Falta el programa que mejora las imágenes. Reinstala EC-PhotoFix.")
    n = 0
    with LOCK:
        for image_id in ids:
            item = IMAGES.get(image_id)
            if item and again and item["status"] in ("done", "saved") and image_id not in QUEUE:
                item.update(status="ready", result=None, base=None, saved_path="", saved_folder="")
            if item and item["status"] in ("ready", "error") and image_id not in QUEUE:
                item["status"], item["error"] = "queued", ""
                QUEUE.append(image_id)
                n += 1
    QUEUE_EVENT.set()
    return n


def cancel(image_id: str) -> None:
    with LOCK:
        item = IMAGES.get(image_id)
        if not item:
            return
        if image_id in QUEUE:
            QUEUE.remove(image_id)
            item["status"] = "ready"
        job = JOBS.get(image_id)
        if job:
            job.cancel()


def remove(image_id: str) -> None:
    """Quitar de la lista. Solo se borran las copias de trabajo de EC-PhotoFix; tus archivos no se tocan."""
    cancel(image_id)
    with LOCK:
        IMAGES.pop(image_id, None)
        if image_id in ORDER:
            ORDER.remove(image_id)
    threading.Thread(target=lambda: (time.sleep(1.5), shutil.rmtree(WORK / image_id, ignore_errors=True)), daemon=True).start()


def busy() -> bool:
    with LOCK:
        return bool(QUEUE) or any(i["status"] == "working" for i in IMAGES.values())


def _worker() -> None:
    while True:
        QUEUE_EVENT.wait()
        with LOCK:
            if not QUEUE:
                QUEUE_EVENT.clear()
                continue
            image_id = QUEUE.pop(0)
            item = IMAGES.get(image_id)
            if not item:
                continue
            item["status"] = "working"
            job = JOBS[image_id] = engine.Job()
            kind, scale, src = item["kind"], item["scale"], item["src"]
            base = Path(item["base"]) if item.get("base") else None
            work = WORK / image_id / f"v{item['version'] + 1}-{time.time_ns() // 1_000_000}"
        started = time.time()
        try:
            assert EXE is not None
            start = start_attempt()
            if FACES is not None and kind in ("person", "old"):
                FACES.set_cpu_only(faces_cpu_wanted())
            result = engine.enhance(EXE, src, work, kind, scale, job, log, faces=FACES if kind in ("person", "old") else None,
                                    base=base, start=start, old=OLD if kind == "old" else None)
            learn_vk()
            if job.attempt_used > start and CONFIG.get("device") == "auto":
                # 1.2.1: esta tarjeta necesitó un intento más seguro: las siguientes imágenes empiezan ahí (sin tirar trabajo)
                CONFIG["gpu_attempt"] = job.attempt_used
                save_config()
                log(f"Recordado: en esta PC Real-ESRGAN funciona con {engine.ATTEMPTS[job.attempt_used] or 'pedazos automáticos'}")
            with LOCK:
                if image_id in IMAGES:
                    new_base = work / "base.png"
                    # resultado nuevo: los retoques de antes ya no aplican
                    item.update(view_edit=str(item["view"]), history=[], retouches=0)
                    item.update(status="done", result=result, seconds=round(time.time() - started, 1),
                                device=job.device or item.get("device", ""), faces=job.faces,
                                base=str(new_base) if new_base.is_file() else (str(base) if base else None),
                                version=item["version"] + 1, saved_path="", saved_folder="")
            log(f"Mejorada: {item['name']} en {time.time() - started:.1f} s ({job.device})")
        except engine.EngineError as exc:
            with LOCK:
                item["status"] = "ready" if job.cancelled else "error"
                item["error"] = "" if job.cancelled else str(exc)
            log(f"No se pudo mejorar {item['name']}: {exc}")
        except Exception as exc:  # noqa: BLE001
            with LOCK:
                item["status"], item["error"] = "error", "Algo salió mal al mejorar esta imagen."
            log(f"Error inesperado con {item['name']}: {exc!r}")
        finally:
            JOBS.pop(image_id, None)


def save(ids: list[str], fmt: str) -> list[dict]:
    out = []
    for image_id in ids:
        with LOCK:
            item = IMAGES.get(image_id)
            if not item or not item.get("result"):
                continue
            result, original, name = item["result"], item["original"], item["name"]
            view, strength = Path(item.get("view_edit") or item["view"]), item.get("strength", 100)
            background = None
            if item["bg"]["mode"] == "remove":
                if item["bg_state"] != "ready":
                    raise engine.EngineError("Espera a que termine de encontrar el fondo.")
                background = (Image.open(item["bg_mask"]), Image.open(item["bg_old"]), item["bg"]["fill"])
        folders = [Path(original).parent] if original else []
        folders.append(pictures_folder())
        saved, last_exc = None, None
        for folder in folders:  # al lado del original; si no se puede escribir ahí, en Imágenes\EC-PhotoFix
            try:
                saved = engine.save_result(result, folder, name, fmt, ui_lang(), view, strength, background)
                break
            except OSError as exc:
                last_exc = exc
                log(f"No pude guardar en {folder}: {exc}")
        if saved is None:
            raise engine.EngineError("No pude guardar la imagen.") from last_exc
        with LOCK:
            item.update(status="saved", saved_path=str(saved), saved_folder=str(saved.parent))
        log(f"Guardada: {saved}")
        out.append({"id": image_id, "path": str(saved)})
    return out


RETOUCH_LOCK = threading.Lock()
MAX_HISTORY = 30


def _drop_old_work(paths) -> None:
    """3.8.2: la imagen de trabajo anterior del retoque ya no hace falta (Deshacer usa los pedazos). Solo las nuestras
    de la carpeta temporal (retoque…/deshacer…); nunca la mejorada original ni nada del usuario."""
    for old in paths:
        old = Path(old)
        if old.parent.parent.parent == WORK and old.parent.name.startswith(("retoque", "deshacer")) and old.suffix in (".bmp", ".png") \
                and not old.name.endswith("-antes.png"):
            with contextlib.suppress(OSError):
                old.unlink()


def retouch(image_id: str, tool, points, radius, offset) -> None:
    """1.7.0: 🩹 Corrector / 🎯 Clonador sobre la imagen mejorada y sobre la copia para la Intensidad."""
    import ecphotofix_retouch as rt

    if tool not in ("heal", "clone"):
        raise ValueError("herramienta inválida")
    pts, r = rt.clean_stroke(points, radius)
    if tool == "clone":
        if not (isinstance(offset, (list, tuple)) and len(offset) == 2):
            raise engine.EngineError("Primero marca de dónde copiar: Alt + clic.")
        offset = (max(-1.0, min(1.0, float(offset[0]))), max(-1.0, min(1.0, float(offset[1]))))
    with RETOUCH_LOCK:
        with LOCK:
            item = IMAGES.get(image_id)
            if not item or not item.get("result"):
                raise engine.EngineError("Primero presiona ✨ Mejorar.")
            if item["status"] in ("queued", "working"):
                raise engine.EngineError("Espera a que termine de mejorarse.")
            result, base = Path(item["result"]), Path(item.get("view_edit") or item["view"])
            n = len(item["history"]) + item["retouches"] + 1
        out_dir = WORK / image_id / f"retoque{n}-{time.time_ns() // 1_000_000}"
        out_dir.mkdir(parents=True, exist_ok=True)
        # 3.8.2: solo se trabaja el pedazo del trazo; para ↶ Deshacer se guarda ese pedazo (antes), no la foto entera
        new_files, undo_patches = [], []
        for src, name in ((result, "resultado"), (base, "base")):
            with Image.open(src) as im:
                im.load()
            edited, box = rt.heal_box(im, pts, r, OLD) if tool == "heal" else rt.clone_box(im, pts, r, offset)
            im.crop(box).save(out_dir / f"{name}-antes.png", compress_level=1)
            undo_patches.append((box, str(out_dir / f"{name}-antes.png")))
            new_files.append(rt.save_work(edited, out_dir / name))
        with LOCK:
            if image_id not in IMAGES:
                return
            item["history"] = (item["history"] + [undo_patches])[-MAX_HISTORY:]
            previous = (item["result"], item.get("view_edit"))
            item.update(result=new_files[0], view_edit=str(new_files[1]), retouches=item["retouches"] + 1,
                        version=item["version"] + 1)
            if item["status"] == "saved":
                item["status"] = "done"
        _drop_old_work(x for x in previous if x)
    log(f"Retoque ({tool}) en {item['name']}")


def undo(image_id: str) -> None:
    """Regresa el último retoque: pega otra vez los pedazos de «antes» (3.8.2)."""
    import ecphotofix_retouch as rt

    with RETOUCH_LOCK:
        with LOCK:
            item = IMAGES.get(image_id)
            if not item or not item["history"]:
                return
            patches = item["history"][-1]
            current = (Path(item["result"]), Path(item.get("view_edit") or item["view"]))
        out_dir = WORK / image_id / f"deshacer-{time.time_ns() // 1_000_000}"
        out_dir.mkdir(parents=True, exist_ok=True)
        new_files = []
        for src, (box, patch), name in zip(current, patches, ("resultado", "base")):
            with Image.open(src) as im:
                im.load()
            with Image.open(patch) as pt:
                im.paste(pt.convert(im.mode), tuple(box[:2]))
            new_files.append(rt.save_work(im, out_dir / name))
        with LOCK:
            if image_id not in IMAGES or not item["history"]:
                return
            item["history"].pop()
            previous = (item["result"], item.get("view_edit"))
            item.update(result=new_files[0], view_edit=str(new_files[1]), retouches=max(0, item["retouches"] - 1),
                        version=item["version"] + 1)
            if item["status"] == "saved":
                item["status"] = "done"
        _drop_old_work(x for x in previous if x)


def open_folder(path: Path) -> None:
    """Abrir el Explorador con el archivo ya seleccionado."""
    if IS_WINDOWS:
        if path.is_file():
            subprocess.Popen(["explorer", "/select,", str(path)])  # noqa: S603,S607
        else:
            os.startfile(str(path if path.is_dir() else path.parent))  # type: ignore[attr-defined]
    elif shutil.which("xdg-open"):
        subprocess.Popen(["xdg-open", str(path.parent if path.is_file() else path)])  # noqa: S603,S607


PICK_LOCK = threading.Lock()
PICK_TITLE = {"es": "Elige tus imágenes", "en": "Choose your images", "pt": "Escolha suas imagens", "zh": "选择你的图片"}
PICK_KIND = {"es": "Imágenes", "en": "Images", "pt": "Imagens", "zh": "图片"}


def pick_files() -> list[str]:
    """La ventana de Windows para elegir archivos (así sabemos de qué carpeta vienen y guardamos al lado)."""
    if not IS_WINDOWS:
        return []
    patterns = ";".join("*" + ext for ext in engine.INPUT_EXTS)
    q = lambda text: str(text).replace("'", "''")  # noqa: E731
    lang = ui_lang()
    script = (
        "Add-Type -AssemblyName System.Windows.Forms;"
        "$owner = New-Object System.Windows.Forms.Form -Property @{TopMost=$true; ShowInTaskbar=$false; Opacity=0; StartPosition='CenterScreen'}; $owner.Show(); $owner.Activate();"
        "$d = New-Object System.Windows.Forms.OpenFileDialog;"
        f"$d.Title = '{q(PICK_TITLE[lang])}';"
        f"$d.Filter = '{q(PICK_KIND[lang])}|{patterns}|*.*|*.*';"
        "$d.InitialDirectory = [Environment]::GetFolderPath('MyPictures');"
        "$d.Multiselect = $true;"
        "if ($d.ShowDialog($owner) -eq 'OK') { [Console]::OutputEncoding = [Text.Encoding]::UTF8; $d.FileNames }"
    )
    with PICK_LOCK:
        result = subprocess.run(["powershell", "-NoProfile", "-STA", "-Command", script], capture_output=True, text=True,  # noqa: S603,S607
                                encoding="utf-8", errors="replace", creationflags=_no_window_flags(), timeout=900)
    return [line.strip() for line in result.stdout.splitlines() if line.strip()]


# ---------------------------------------------------------------------------
# Ventana
# ---------------------------------------------------------------------------
def _app_browser() -> str | None:
    if not IS_WINDOWS:
        return shutil.which("chromium") or shutil.which("google-chrome")
    bases = [os.environ.get(name) for name in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")]
    for rel in (Path("Microsoft/Edge/Application/msedge.exe"), Path("Google/Chrome/Application/chrome.exe")):
        for base in bases:
            if base and (Path(base) / rel).is_file():
                return str(Path(base) / rel)
    return None


def open_app_window(url: str, size: str = "1240,860") -> None:
    browser = _app_browser()
    if browser:
        with contextlib.suppress(OSError):
            subprocess.Popen([browser, f"--app={url}", f"--window-size={size}"], close_fds=True)  # noqa: S603
            return
    webbrowser.open(url)


def _instance_alive(port: int, timeout: float = 4.0) -> bool:
    """¿El EC-PhotoFix que ya está abierto responde? (Si se trabó, no contesta.)"""
    import urllib.request

    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/ping", timeout=timeout) as r:  # noqa: S310
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def _close_stale_instances() -> int:
    """Cerrar a la fuerza las copias de EC-PhotoFix que se quedaron trabadas por detrás (todas menos esta)."""
    if not IS_WINDOWS:
        return 0
    import csv
    import io

    exe = Path(sys.executable).name if getattr(sys, "frozen", False) else "ecphotofix.exe"
    me, flags, closed = os.getpid(), _no_window_flags(), 0
    try:
        out = subprocess.run(["tasklist", "/FI", f"IMAGENAME eq {exe}", "/FO", "CSV", "/NH"], capture_output=True,  # noqa: S603,S607
                             text=True, timeout=10, creationflags=flags).stdout
        for row in csv.reader(io.StringIO(out)):
            if len(row) > 1 and row[0].lower() == exe.lower() and row[1].isdigit() and int(row[1]) != me:
                r = subprocess.run(["taskkill", "/PID", row[1], "/T", "/F"], capture_output=True, timeout=10,  # noqa: S603,S607
                                   creationflags=flags)
                closed += r.returncode == 0
        # y el Real-ESRGAN que esa copia haya dejado corriendo
        subprocess.run(["taskkill", "/IM", "realesrgan-ncnn-vulkan.exe", "/F"], capture_output=True, timeout=10,  # noqa: S603,S607
                       creationflags=flags)
    except Exception as exc:  # noqa: BLE001
        log(f"No pude cerrar las copias trabadas: {exc}")
    return closed


# ---------------------------------------------------------------------------
# Servidor
# ---------------------------------------------------------------------------
LAST_PING = time.time()
LAST_LOAD = 0.0  # última vez que una ventana cargó la página (al abrirse o recargarse)
# En Windows el tipo se lee del registro (a veces viene mal): estos los fijamos
for _ext, _type in ((".bmp", "image/bmp"), (".png", "image/png"), (".webp", "image/webp"), (".jpg", "image/jpeg")):
    mimetypes.add_type(_type, _ext)
IMG_RE = re.compile(r"/img/([0-9a-f]{12})/(original|result|thumb|mask|base)")


class Handler(BaseHTTPRequestHandler):
    port = DEFAULT_PORT
    server_version = APP_NAME
    sys_version = ""
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:  # noqa: ANN002
        text = fmt % args
        if any(x in text for x in ("/api/ping", "/api/state", "/img/")):
            return
        log("HTTP " + text)

    def end_headers(self) -> None:
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _local_request(self) -> bool:
        try:
            if not ipaddress.ip_address(self.client_address[0]).is_loopback:
                return False
        except ValueError:
            return False
        host = (urlsplit("//" + (self.headers.get("Host") or "")).hostname or "").lower()
        return host in LOCAL_HOSTS

    def _same_origin(self) -> bool:
        origin = self.headers.get("Origin")
        if not origin:
            return True
        parts = urlsplit(origin)
        return (parts.hostname or "").lower() in LOCAL_HOSTS and parts.port == self.port

    def send_json(self, data: object, status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path: Path, data: bytes | None = None) -> None:
        data = path.read_bytes() if data is None else data
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype += "; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        if path.suffix == ".html":
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
                             "script-src 'self' 'unsafe-inline'; connect-src 'self'")
        self.end_headers()
        self.wfile.write(data)

    def read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length > 1024 * 1024:
            raise ValueError("demasiado grande")
        data = json.loads(self.rfile.read(length) or b"{}")
        if not isinstance(data, dict):
            raise ValueError("JSON inválido")
        return data

    def state(self) -> dict:
        with LOCK:
            images = [public_image(IMAGES[i]) for i in ORDER if i in IMAGES]
        import ec_gpus

        gpu = chosen_gpu()
        return {"version": APP_VERSION, "images": images, "cfg": CONFIG, "engine": EXE is not None, "busy": busy(),
                "gpus": ec_gpus.options(), "gpu_now": gpu["name"] if gpu else "",
                "faces_model": FACES is not None, "bg_ai": BG_AI is not None, "old_model": OLD is not None,
                "pictures": str(pictures_folder()), "update": UPDATER.public()}

    # ---------- GET ----------
    def do_GET(self) -> None:  # noqa: N802
        global LAST_PING
        if not self._local_request():
            self.send_error(403)
            return
        path = urlsplit(self.path).path
        if path in ("/", "/index.html"):
            global LAST_LOAD
            LAST_LOAD = time.time()
            html = (WEB_ROOT / "index.html").read_text(encoding="utf-8")
            html = html.replace('<html lang="es">', f'<html lang="{ui_lang()}">', 1)
            self.send_file(WEB_ROOT / "index.html", html.encode("utf-8"))
        elif path.startswith("/img/") and path.endswith((".png", ".ico", ".svg")) and "/" not in path[5:]:
            target = WEB_ROOT / "img" / path[5:]
            if target.is_file():
                self.send_file(target)
            else:
                self.send_error(404)
        elif m := IMG_RE.fullmatch(path):
            with LOCK:
                item = IMAGES.get(m.group(1))
                target = None
                if item:
                    target = {"original": item["view"], "thumb": item["view"].parent / "mini.png",
                              "result": item.get("result"), "mask": item.get("bg_preview"),
                              "base": item.get("view_edit")}[m.group(2)]
            if target and Path(target).is_file():
                self.send_file(Path(target))
            else:
                self.send_error(404)
        elif path == "/api/ping":
            LAST_PING = time.time()
            self.send_json({"ok": True})
        elif path == "/api/info":
            self.send_json({"app": APP_NAME, "version": APP_VERSION, "build": BUILD_DATE, "engine": EXE is not None,
                            "faces": FACES is not None, "bg_ai": BG_AI is not None, "old": OLD is not None,
                            "exts": list(engine.INPUT_EXTS)})
        elif path == "/api/state":
            LAST_PING = time.time()
            self.send_json(self.state())
        elif path == "/api/update":
            self.send_json(UPDATER.public())
        else:
            self.send_error(404)

    # ---------- POST ----------
    def do_POST(self) -> None:  # noqa: N802
        if not self._local_request() or not self._same_origin():
            self.send_error(403)
            return
        path = urlsplit(self.path).path
        try:
            if path == "/api/upload":
                # La imagen que se arrastró a la ventana, tal cual (sin JSON). El encabezado propio X-EC impide
                # que otra página web mande archivos aquí (el navegador tendría que preguntar antes, y no contestamos).
                if self.headers.get("X-EC") != "1":
                    self.send_error(403)
                    return
                length = int(self.headers.get("Content-Length") or 0)
                if length > engine.MAX_INPUT_BYTES:
                    self.rfile.read(length)
                    raise engine.EngineError("La imagen pesa más de 80 MB.")
                data = self.rfile.read(length)
                item = add_image(data, unquote(self.headers.get("X-File-Name") or "imagen.png"))
                self.send_json({"ok": True, "id": item["id"]})
                return
            if not self.headers.get("Content-Type", "").lower().startswith("application/json"):
                self.send_error(415)
                return
            body = self.read_json()
            if path == "/api/pick":
                added, errors = [], []
                for p in pick_files():
                    try:
                        added.append(add_image(None, Path(p).name, Path(p))["id"])
                    except engine.EngineError as exc:
                        errors.append({"name": Path(p).name, "error": str(exc)})
                self.send_json({"ok": True, "ids": added, "errors": errors})
            elif path == "/api/set":
                if isinstance(body.get("bg"), dict):
                    set_background(str(body.get("id")), body["bg"])
                else:
                    set_options(str(body.get("id")), body.get("kind"), body.get("scale"), body.get("strength"))
                self.send_json({"ok": True})
            elif path == "/api/enhance":
                ids = [str(x) for x in body.get("ids") or []]
                self.send_json({"ok": True, "queued": enqueue(ids, again=body.get("again") is True)})
            elif path == "/api/cancel":
                cancel(str(body.get("id")))
                self.send_json({"ok": True})
            elif path == "/api/retouch":
                retouch(str(body.get("id")), body.get("tool"), body.get("points"), body.get("radius"), body.get("offset"))
                self.send_json({"ok": True})
            elif path == "/api/undo":
                undo(str(body.get("id")))
                self.send_json({"ok": True})
            elif path == "/api/remove":
                for image_id in [str(x) for x in body.get("ids") or []]:
                    remove(image_id)
                self.send_json({"ok": True})
            elif path == "/api/save":
                fmt = body.get("format") if body.get("format") in engine.FORMATS else CONFIG["format"]
                self.send_json({"ok": True, "saved": save([str(x) for x in body.get("ids") or []], fmt)})
            elif path == "/api/open":
                with LOCK:
                    item = IMAGES.get(str(body.get("id")))
                    target = Path(item["saved_path"]) if item and item.get("saved_path") else pictures_folder()
                open_folder(target)
                self.send_json({"ok": True})
            elif path == "/api/settings":
                if body.get("ui_language") in LANGS:
                    CONFIG["ui_language"] = body["ui_language"]
                if body.get("format") in engine.FORMATS:
                    CONFIG["format"] = body["format"]
                if body.get("device") in DEVICES:
                    CONFIG["device"] = body["device"]
                if isinstance(body.get("gpu_name"), str):
                    CONFIG["gpu_name"] = body["gpu_name"][:200]
                if isinstance(body.get("prefer_gpu"), bool):
                    CONFIG["prefer_gpu"] = body["prefer_gpu"]
                if body.get("reset") is True:
                    CONFIG.update({k: DEFAULT_CONFIG[k] for k in RESET_KEYS})
                    log("Ajustes restablecidos (formato, «Usar» y tarjeta preferente).")
                apply_devices()
                save_config()
                self.send_json({"ok": True, "cfg": CONFIG})
            elif path == "/api/update/check":
                UPDATER.check(force=True)
                self.send_json({"ok": True})
            elif path == "/api/update/install":
                UPDATER.install()
                self.send_json({"ok": True})
            else:
                self.send_json({"ok": False, "error": "No encontrado."}, 404)
        except (engine.EngineError, RuntimeError) as exc:
            self.send_json({"ok": False, "error": str(exc)}, 400)
        except (ValueError, TypeError):
            self.send_json({"ok": False, "error": "Solicitud inválida."}, 400)
        except Exception as exc:  # noqa: BLE001
            log(f"Error en {path}: {exc!r}")
            self.send_json({"ok": False, "error": "Algo salió mal."}, 500)


from ecphotofix_update import Updater  # noqa: E402

UPDATER = Updater(app=APP_NAME, repo=APP_NAME, tag_prefix="v", current=APP_VERSION, folder=HOME / "updates", log=log,
                  busy=lambda: "Espera a que terminen de mejorarse tus imágenes." if busy() else "",
                  extra_args=lambda: [f"/LANG={ui_lang()}"])


def _idle_watch(server: ThreadingHTTPServer) -> None:
    """Cerrarse cuando ya no hay ventana abierta (y no se está mejorando nada)."""
    while True:
        time.sleep(10)
        if busy():
            continue
        if time.time() - LAST_PING > IDLE_EXIT_SECONDS:
            log("Sin ventana abierta: EC-PhotoFix se cierra.")
            threading.Thread(target=server.shutdown, daemon=True).start()
            return

class AppServer(ThreadingHTTPServer):
    """En Windows, SO_REUSEADDR (lo que activa ThreadingHTTPServer) deja que OTRA copia de la app abra el mismo
    puerto mientras la primera sigue viva, y quedaban dos a la vez. Sin él, el segundo no puede abrirlo."""
    allow_reuse_address = os.name != "nt"

    def handle_error(self, request, client_address) -> None:
        if isinstance(sys.exc_info()[1], (ConnectionAbortedError, ConnectionResetError, BrokenPipeError)):
            return  # la ventana cortó una petición (cerró, recargó o adelantó un audio): no es un error
        super().handle_error(request, client_address)


def _port_answers(port: int) -> bool:
    """¿Hay una copia viva de la app en ese puerto? (cualquier respuesta HTTP cuenta)."""
    import urllib.error
    import urllib.request

    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=3):  # noqa: S310
            return True
    except urllib.error.HTTPError:
        return True
    except OSError:
        return False


def _open_server(port: int, handler):
    """Abre el puerto. Si está ocupado y nadie contesta (una copia que se está cerrando), reintenta unos segundos."""
    import time as _time

    for attempt in range(20):
        try:
            return AppServer(("127.0.0.1", port), handler)
        except OSError:
            if attempt == 0 and _port_answers(port):
                return None  # ya está abierta: solo mostrar su ventana
            _time.sleep(0.5)
    return None



def _clean_work() -> None:
    """Las copias de trabajo de la vez pasada (solo de EC-PhotoFix, nunca imágenes tuyas)."""
    if WORK.is_dir():
        for child in WORK.iterdir():
            if re.fullmatch(r"[0-9a-f]{12}", child.name):
                shutil.rmtree(child, ignore_errors=True)
    WORK.mkdir(parents=True, exist_ok=True)


def main() -> int:
    global LAST_PING
    parser = argparse.ArgumentParser(description=f"{APP_NAME} {APP_VERSION}")
    parser.add_argument("--port", type=int, help=f"puerto (por defecto {DEFAULT_PORT})")
    parser.add_argument("--no-browser", action="store_true", help="no abrir la ventana")
    parser.add_argument("--stay", action="store_true", help="no cerrarse al cerrar la ventana")
    parser.add_argument("--after-update", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--version", action="version", version=f"{APP_NAME} {APP_VERSION} {BUILD_DATE}".strip())
    args = parser.parse_args()

    port = args.port or DEFAULT_PORT
    url = f"http://127.0.0.1:{port}/"
    handler = type("PhotoFixHandler", (Handler,), {"port": port})
    try:
        server = AppServer(("127.0.0.1", port), handler)
    except OSError:
        # Ya hay un EC-PhotoFix abierto. Si responde, solo mostrar su ventana.
        # Si NO responde (se quedó trabado), cerrarlo y arrancar limpio.
        server = None
        if not _instance_alive(port):
            n = _close_stale_instances()
            log(f"Había un EC-PhotoFix trabado: cerré {n}. Arranco de nuevo.")
            for _ in range(20):
                time.sleep(0.5)
                try:
                    server = AppServer(("127.0.0.1", port), handler)
                    break
                except OSError:
                    continue
        if server is None:
            if not args.no_browser:
                open_app_window(url)
            return 0
    server.daemon_threads = True
    _clean_work()
    log(f"{APP_NAME} {APP_VERSION} ({BUILD_DATE or 'desarrollo'}) en {url} · Real-ESRGAN: {EXE or 'NO ENCONTRADO'}")
    threading.Thread(target=_worker, daemon=True).start()
    LAST_PING = time.time()
    if not args.stay:
        threading.Thread(target=_idle_watch, args=(server,), daemon=True).start()
    if not args.no_browser and args.after_update:
        # Tras actualizar: si la ventana vieja sigue abierta, se recarga sola con esta versión;
        # solo abrir una nueva si en unos segundos ninguna se reporta.
        started = time.time()
        # Antes bastaba con que la ventana vieja preguntara una vez; si luego se cerraba sola (o la cerrabas),
        # no quedaba ninguna. Ahora solo se omite si la vieja de verdad se recargó con esta versión.
        threading.Timer(10, lambda: None if LAST_LOAD > started else open_app_window(url)).start()
    elif not args.no_browser:
        threading.Timer(0.6, open_app_window, args=(url,)).start()
    threading.Timer(8, UPDATER.check).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        for job in list(JOBS.values()):
            job.cancel()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
