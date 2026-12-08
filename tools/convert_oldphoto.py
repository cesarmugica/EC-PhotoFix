"""Modelos de «🕰️ Foto vieja» (1.6.0), desde las fuentes oficiales:

- Detector de rayones de «Bringing Old Photos Back to Life» (Microsoft, MIT): la U-Net de Global/detection_models,
  pesos checkpoints/detection/FT_Epoch_latest.pt del Release v1.0 (global_checkpoints.zip). → scratch-detector.onnx
- LaMa (Apache-2.0) para rellenar, en ONNX de Carve/LaMa-ONNX (lama_fp32.onnx, 512×512 fijo). → lama-512.onnx
  Se copia, se imprime su huella y cómo espera los datos (nombres, formas, rangos), y se prueba.

Lo corre GitHub Actions (.github/workflows/modelos.yml con script=convert_oldphoto.py).
    python tools/convert_oldphoto.py <carpeta de salida>
"""
from __future__ import annotations

import hashlib
import sys
import types
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

MS = "https://github.com/microsoft/Bringing-Old-Photos-Back-to-Life"
RAW = "https://raw.githubusercontent.com/microsoft/Bringing-Old-Photos-Back-to-Life/master/Global/detection_models/"
LAMA = "https://huggingface.co/Carve/LaMa-ONNX/resolve/main/lama_fp32.onnx"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, target: Path) -> Path:
    if not target.exists():
        print("Bajando", url, flush=True)
        urllib.request.urlretrieve(url, target)  # noqa: S310
    print(f"  {target.name}: {target.stat().st_size:,} bytes, sha256 {sha256(target)}")
    return target


def detector(work: Path, out: Path) -> Path:
    z = fetch(f"{MS}/releases/download/v1.0/global_checkpoints.zip", work / "global_checkpoints.zip")
    with zipfile.ZipFile(z) as zf:
        name = next(n for n in zf.namelist() if n.endswith("detection/FT_Epoch_latest.pt"))
        pt = work / "FT_Epoch_latest.pt"
        pt.write_bytes(zf.read(name))
    z.unlink()  # 2 GB que ya no hacen falta
    print(f"  detector: {pt.stat().st_size:,} bytes, sha256 {sha256(pt)}")
    pkg = work / "detection_models"
    pkg.mkdir(exist_ok=True)
    for f in ("networks.py", "antialiasing.py"):
        fetch(RAW + f, pkg / f)
    (pkg / "__init__.py").write_text("")
    # sync_batchnorm solo se usa para entrenar con varias tarjetas: un sustituto que no hace nada
    sb = types.ModuleType("detection_models.sync_batchnorm")
    sb.DataParallelWithCallback = lambda m, *a, **k: m
    sys.modules["detection_models.sync_batchnorm"] = sb
    sys.path.insert(0, str(work))
    from detection_models import networks

    net = networks.UNet(in_channels=1, out_channels=1, depth=4, conv_num=2, wf=6, padding=True, batch_norm=True,
                        up_mode="upsample", with_tanh=False, sync_bn=False, antialiasing=True)
    state = torch.load(pt, map_location="cpu", weights_only=False)
    net.load_state_dict(state["model_state"], strict=True)
    net.eval()

    class WithSigmoid(torch.nn.Module):  # como detection.py: P = sigmoid(model(x))
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, x):
            return torch.sigmoid(self.m(x))

    model = WithSigmoid(net).eval()
    target = out / "scratch-detector.onnx"
    x = torch.rand(1, 1, 256, 320) * 2 - 1
    torch.onnx.export(model, x, str(target), opset_version=17, input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {2: "h", 3: "w"}, "output": {2: "h", 3: "w"}}, do_constant_folding=True,
                      dynamo=False)
    sess = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    for shape in ((256, 320), (384, 512)):
        xx = torch.rand(1, 1, *shape) * 2 - 1
        with torch.no_grad():
            ref = model(xx).numpy()
        got = sess.run(None, {"input": xx.numpy()})[0]
        diff = float(np.abs(ref - got).max())
        print(f"{target.name} {shape}: diferencia máxima con PyTorch {diff:.6f}")
        assert got.shape == ref.shape and diff < 1e-3
    # media precisión: la mitad de peso (75 MB). Se revisa que casi ningún punto cambie de «rayón» a «no rayón».
    import onnx
    from onnxconverter_common import float16

    half = out / "scratch-detector-fp16.onnx"
    onnx.save(float16.convert_float_to_float16(onnx.load(str(target)), keep_io_types=True), str(half))
    s16 = ort.InferenceSession(str(half), providers=["CPUExecutionProvider"])
    xx = (torch.rand(1, 1, 256, 384) * 2 - 1).numpy()
    a, b = sess.run(None, {"input": xx})[0], s16.run(None, {"input": xx})[0]
    flips = int(((a >= 0.4) != (b >= 0.4)).sum())
    print(f"{half.name}: diferencia máxima {float(np.abs(a - b).max()):.4f}, puntos que cambian de lado {flips} de {a.size}")
    assert flips <= a.size * 0.002
    target.unlink()
    return half


def lama(work: Path, out: Path) -> Path:
    target = out / "lama-512.onnx"
    fetch(LAMA, target)
    sess = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    for i in sess.get_inputs():
        print("  entrada:", i.name, i.shape, i.type)
    for o in sess.get_outputs():
        print("  salida:", o.name, o.shape, o.type)
    rng = np.random.default_rng(0)
    img = rng.random((1, 3, 512, 512), dtype=np.float32) * 0.2 + 0.4   # gris parejo con poquito ruido
    mask = np.zeros((1, 1, 512, 512), np.float32)
    mask[:, :, 200:260, 100:400] = 1
    names = [i.name for i in sess.get_inputs()]
    y = sess.run(None, {names[0]: img, names[1]: mask})[0]
    print(f"  prueba: salida min {y.min():.3f} max {y.max():.3f} media {y.mean():.3f} (entrada 0–1, media {img.mean():.3f})")
    return target


def main() -> int:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "modelos").resolve()
    work = out / "_trabajo"
    work.mkdir(parents=True, exist_ok=True)
    files = [detector(work, out), lama(work, out)]
    lines = [f"{sha256(f)}  {f.name}" for f in files]
    (out / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n")
    (out / "LICENSE-MICROSOFT-OLD-PHOTOS.txt").write_bytes(urllib.request.urlopen(f"{MS}/raw/master/LICENSE").read())  # noqa: S310
    for f in sorted(out.glob("*.*")):
        print(f"{f.name:36} {f.stat().st_size / 1e6:8.1f} MB")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
