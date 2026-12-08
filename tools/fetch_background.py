"""Copia el modelo de quitar fondo (ISNet, «isnet-general-use») a un Release propio de EC-PhotoFix.

ISNet (DIS, Xuebin Qin, Apache-2.0) en ONNX tal como lo publica rembg (MIT) en su Release v0.0.0.
Se verifica la huella antes de copiarlo, para que el instalador no dependa de que ese archivo siga ahí.
Lo corre GitHub Actions (.github/workflows/modelos.yml con script=fetch_background.py).
    python tools/fetch_background.py <carpeta de salida>
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort

URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/isnet-general-use.onnx"
SHA256 = "60920e99c45464f2ba57bee2ad08c919a52bbf852739e96947fbb4358c0d964a"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "modelos").resolve()
    out.mkdir(parents=True, exist_ok=True)
    target = out / "isnet-general-use.onnx"
    print("Bajando", URL, flush=True)
    urllib.request.urlretrieve(URL, target)  # noqa: S310
    got = sha256(target)
    print(f"{target.name}: {target.stat().st_size:,} bytes, sha256 {got}")
    assert got == SHA256, "La huella de ISNet no coincide"
    sess = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    y = sess.run(None, {sess.get_inputs()[0].name: np.zeros((1, 3, 1024, 1024), np.float32)})[0]
    print("ISNet abre y responde:", y.shape)
    (out / "SHA256SUMS.txt").write_text(f"{got}  {target.name}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
