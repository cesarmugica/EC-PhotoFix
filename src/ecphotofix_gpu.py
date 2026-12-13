"""EC-PhotoFix — 3.8.1: «Usar preferentemente la tarjeta de video» para el resto de la IA
(fondo con IA, rayones de fotos viejas, relleno LaMa del Corrector).

Apagado (lo normal): todo eso va en el procesador, como siempre — es lo que funciona bien en cualquier PC.
Encendido: se intenta con DirectML (cualquier tarjeta en Windows). Antes de usarla se hace una prueba chiquita:
la misma entrada en la tarjeta y en el procesador; si no salen casi iguales (tarjetas que «inventan», como la
Intel HD 520 con GFPGAN), se queda en el procesador. Si algo falla, nunca se rompe: procesador.
"""
from __future__ import annotations

import contextlib
from collections.abc import Callable
from pathlib import Path

import numpy as np

DML = "DmlExecutionProvider"
DEVICE_ID: int | None = None  # 3.9.0: la tarjeta elegida (orden de DirectML); None = la que Windows ponga primero


def dml() -> tuple | str:
    return (DML, {"device_id": DEVICE_ID}) if DEVICE_ID is not None else DML
CPU = "CPUExecutionProvider"


def _opts(gpu: bool):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    if gpu:  # DirectML pide estas dos
        opts.enable_mem_pattern = False
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return opts


def agree(a: list, b: list) -> bool:
    """¿Las salidas de la tarjeta (b) se parecen a las del procesador (a)? (fp16 en la tarjeta cambia poquito)."""
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        x, y = np.asarray(x, np.float64).ravel(), np.asarray(y, np.float64).ravel()
        if x.shape != y.shape or not np.isfinite(y).all():
            return False
        span = max(float(x.max() - x.min()), 1e-6)
        if float(np.abs(x - y).mean()) / span > 0.03:
            return False
        if x.std() > 1e-6 and y.std() > 1e-6 and float(np.corrcoef(x, y)[0, 1]) < 0.98:
            return False
    return True


def session(path: Path, gpu: bool, probe: Callable[[object], dict] | None, log: Callable[[str], None], name: str):
    """Sesión de ONNX Runtime → (sesión, "gpu"|"cpu"). «probe(sesión)» arma una entrada de prueba chiquita."""
    import onnxruntime as ort

    cpu = ort.InferenceSession(str(path), _opts(False), providers=[CPU])
    if not gpu:
        return cpu, "cpu"
    if DML not in ort.get_available_providers():
        log(f"{name}: no hay DirectML en esta PC; sigo con el procesador.")
        return cpu, "cpu"
    try:
        dml = ort.InferenceSession(str(path), _opts(True), providers=[globals()["dml"](), CPU])
        if probe is not None:
            feed = probe(cpu)
            if not agree(cpu.run(None, feed), dml.run(None, feed)):
                log(f"{name}: la tarjeta de video da resultados distintos; sigo con el procesador.")
                return cpu, "cpu"
        log(f"{name}: en la tarjeta de video.")
        return dml, "gpu"
    except Exception as exc:  # noqa: BLE001
        log(f"{name}: la tarjeta de video falló ({exc.__class__.__name__}); sigo con el procesador.")
        with contextlib.suppress(Exception):
            del dml
        return cpu, "cpu"


def pattern(h: int, w: int, channels: int = 3) -> np.ndarray:
    """Imagen de prueba (0–1) con orillas, degradados y detalle, para comparar tarjeta y procesador."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = [0.5 + 0.4 * np.sin(xx / 7 + c) * np.cos(yy / 11 - c) for c in range(channels)]
    img = np.stack(base)
    img[:, h // 4: h // 2, w // 4: w // 2] = 0.9
    img[:, h // 2: 3 * h // 4, w // 2: 3 * w // 4] = 0.1
    return np.clip(img, 0, 1)[None].astype(np.float32)
