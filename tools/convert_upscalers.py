"""Convierte a ONNX los modelos de respaldo con el procesador de EC-PhotoFix (1.3.0), desde los pesos OFICIALES:

- realesr-general-x4v3 (fotos) y realesr-animevideov3 (dibujos), de Real-ESRGAN (BSD-3, Xintao Wang).
  Son la red compacta SRVGGNetCompact: unas 10 veces más rápidas que realesrgan-x4plus y en precisión completa
  (fp32), así que en el procesador no salen negras como en algunas tarjetas.

Lo corre GitHub Actions (.github/workflows/modelos.yml con script=convert_upscalers.py). Revisa que el ONNX
dé lo mismo que PyTorch antes de entregarlo.
    python tools/convert_upscalers.py <carpeta de salida>
"""
from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn
from torch.nn import functional as F

BASE = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/"
MODELS = {  # nombre: (archivo oficial, num_conv)
    "realesr-general-x4v3": ("realesr-general-x4v3.pth", 32),
    "realesr-animevideov3": ("realesr-animevideov3.pth", 16),
}


class SRVGGNetCompact(nn.Module):
    """La misma red que realesrgan/archs/srvgg_arch.py (mismos nombres de pesos), sin basicsr."""

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_conv=16, upscale=4):
        super().__init__()
        self.upscale = upscale
        self.body = nn.ModuleList([nn.Conv2d(num_in_ch, num_feat, 3, 1, 1), nn.PReLU(num_parameters=num_feat)])
        for _ in range(num_conv):
            self.body.append(nn.Conv2d(num_feat, num_feat, 3, 1, 1))
            self.body.append(nn.PReLU(num_parameters=num_feat))
        self.body.append(nn.Conv2d(num_feat, num_out_ch * upscale * upscale, 3, 1, 1))
        self.upsampler = nn.PixelShuffle(upscale)

    def forward(self, x):
        out = x
        for layer in self.body:
            out = layer(out)
        out = self.upsampler(out)
        return out + F.interpolate(x, scale_factor=self.upscale, mode="nearest")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "modelos").resolve()
    work = out / "_trabajo"
    work.mkdir(parents=True, exist_ok=True)
    for name, (file, num_conv) in MODELS.items():
        pth = work / file
        if not pth.exists():
            print("Bajando", BASE + file, flush=True)
            urllib.request.urlretrieve(BASE + file, pth)  # noqa: S310
        print(f"  {file}: {pth.stat().st_size:,} bytes, sha256 {sha256(pth)}")
        net = SRVGGNetCompact(num_conv=num_conv)
        state = torch.load(pth, map_location="cpu", weights_only=False)
        net.load_state_dict(state.get("params", state.get("params_ema", state)), strict=True)
        net.eval()
        target = out / f"{name}.onnx"
        x = torch.rand(1, 3, 64, 80)
        torch.onnx.export(net, x, str(target), opset_version=17, input_names=["input"], output_names=["output"],
                          dynamic_axes={"input": {2: "h", 3: "w"}, "output": {2: "h4", 3: "w4"}},
                          do_constant_folding=True, dynamo=False)
        sess = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
        for shape in ((64, 80), (100, 37)):
            xx = torch.rand(1, 3, *shape)
            with torch.no_grad():
                ref = net(xx).numpy()
            got = sess.run(None, {"input": xx.numpy()})[0]
            diff = float(np.abs(ref - got).max())
            print(f"{target.name} {shape}: diferencia máxima con PyTorch {diff:.6f}")
            assert got.shape == (1, 3, shape[0] * 4, shape[1] * 4) and diff < 1e-3
    lines = [f"{sha256(f)}  {f.name}" for f in sorted(out.glob("*.onnx"))]
    (out / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n")
    for f in sorted(out.glob("*.*")):
        print(f"{f.name:32} {f.stat().st_size / 1e6:8.2f} MB")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
