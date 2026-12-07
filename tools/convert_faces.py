"""Convierte a ONNX los modelos de caras de EC-PhotoFix, desde los pesos OFICIALES (no copias de terceros):

- GFPGAN v1.4 (TencentARC, Apache-2.0 + componentes de terceros, ver su LICENSE) → gfpgan-1.4.onnx y gfpgan-1.4-fp16.onnx
- RetinaFace mobilenet0.25 de facexlib (MIT) → retinaface-mobile0.25.onnx (encuentra caras y sus 5 puntos)

Lo corre GitHub Actions (.github/workflows/modelos.yml). Necesita torch 2.5 (CPU), torchvision, onnx,
onnxruntime y onnxconverter-common. Revisa que el ONNX dé lo mismo que PyTorch antes de entregarlo.
    python tools/convert_faces.py <carpeta de salida>
"""
from __future__ import annotations

import hashlib
import re
import subprocess
import sys
import types
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

WEIGHTS = {
    "GFPGANv1.4.pth": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth",
    "detection_mobilenet0.25_Final.pth": "https://github.com/xinntao/facexlib/releases/download/v0.1.0/detection_mobilenet0.25_Final.pth",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def fetch(work: Path) -> dict[str, Path]:
    out = {}
    for name, url in WEIGHTS.items():
        target = work / name
        if not target.exists():
            print("Bajando", url, flush=True)
            urllib.request.urlretrieve(url, target)  # noqa: S310
        print(f"  {name}: {target.stat().st_size:,} bytes, sha256 {sha256(target)}")
        out[name] = target
    return out


def code(work: Path) -> Path:
    """El código de las redes (gfpgan y facexlib de PyPI), sin instalar sus paquetes completos."""
    src = work / "src"
    if not src.exists():
        subprocess.run([sys.executable, "-m", "pip", "download", "--no-deps", "-q", "gfpgan==1.3.8", "facexlib==0.3.0",
                        "-d", str(work / "whl")], check=True)
        for whl in (work / "whl").glob("*.whl"):
            zipfile.ZipFile(whl).extractall(work / "x")
        pkg = src / "ecpf_nets"
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text("")
        x = work / "x"
        for f in ("gfpgan/archs/gfpganv1_clean_arch.py", "gfpgan/archs/stylegan2_clean_arch.py",
                  "facexlib/detection/retinaface_net.py"):
            text = (x / f).read_text(encoding="utf-8")
            text = text.replace("from .stylegan2_clean_arch", "from ecpf_nets.stylegan2_clean_arch")
            (pkg / Path(f).name).write_text(text, encoding="utf-8")
        # Copiar «LICENSE» de GFPGAN si viene en el paquete
        for lic in x.glob("gfpgan-*.dist-info/LICENSE*"):
            (work / "LICENSE-GFPGAN.txt").write_bytes(lic.read_bytes())
    # basicsr solo se usa para registrar la red y para inicializar pesos (que luego se reemplazan): un sustituto basta
    basicsr = types.ModuleType("basicsr")
    utils, registry, archs, arch_util = (types.ModuleType(n) for n in
                                         ("basicsr.utils", "basicsr.utils.registry", "basicsr.archs", "basicsr.archs.arch_util"))

    class _Reg:
        def register(self, *a, **k):
            return (lambda obj: obj) if not a or not callable(a[0]) else a[0]

    registry.ARCH_REGISTRY = _Reg()
    arch_util.default_init_weights = lambda *a, **k: None
    for name, mod in {"basicsr": basicsr, "basicsr.utils": utils, "basicsr.utils.registry": registry,
                      "basicsr.archs": archs, "basicsr.archs.arch_util": arch_util}.items():
        sys.modules[name] = mod
    sys.path.insert(0, str(src))
    return src


# ---------------------------------------------------------------------------
class GfpganOnly(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x, return_rgb=False, randomize_noise=False)[0]


def export_gfpgan(pth: Path, out: Path) -> Path:
    from ecpf_nets.gfpganv1_clean_arch import GFPGANv1Clean

    net = GFPGANv1Clean(out_size=512, num_style_feat=512, channel_multiplier=2, decoder_load_path=None, fix_decoder=False,
                        num_mlp=8, input_is_latent=True, different_w=True, narrow=1, sft_half=True)
    state = torch.load(pth, map_location="cpu", weights_only=False)
    net.load_state_dict(state["params_ema"] if "params_ema" in state else state["params"], strict=True)
    model = GfpganOnly(net).eval()
    target = out / "gfpgan-1.4.onnx"
    x = torch.rand(1, 3, 512, 512) * 2 - 1
    torch.onnx.export(model, x, str(target), opset_version=17, input_names=["input"], output_names=["output"],
                      do_constant_folding=True, dynamo=False)
    with torch.no_grad():
        ref = model(x).numpy()
    got = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"]).run(None, {"input": x.numpy()})[0]
    diff = float(np.abs(ref - got).max())
    print(f"GFPGAN ONNX listo: diferencia máxima con PyTorch {diff:.5f}")
    assert diff < 2e-2, "El ONNX de GFPGAN no da lo mismo que PyTorch"
    return target


def to_fp16(src: Path, x: np.ndarray) -> Path:
    from onnxconverter_common import float16

    model = float16.convert_float_to_float16(onnx.load(str(src)), keep_io_types=True)
    target = src.with_name(src.stem + "-fp16.onnx")
    onnx.save(model, str(target))
    ref = ort.InferenceSession(str(src), providers=["CPUExecutionProvider"]).run(None, {"input": x})[0]
    got = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"]).run(None, {"input": x})[0]
    print(f"{target.name}: diferencia máxima con fp32 {float(np.abs(ref - got).max()):.5f} (media {float(np.abs(ref - got).mean()):.5f})")
    return target


# ---------------------------------------------------------------------------
class RetinaFaceMobile(torch.nn.Module):
    """La RetinaFace de facexlib (mobilenet0.25), sin cv2 ni torchvision: mismas capas y mismos nombres de pesos."""

    def __init__(self):
        super().__init__()
        from ecpf_nets.retinaface_net import FPN, SSH, MobileNetV1, make_bbox_head, make_class_head, make_landmark_head

        backbone = MobileNetV1()
        self.body = torch.nn.Module()
        self.body.stage1, self.body.stage2, self.body.stage3 = backbone.stage1, backbone.stage2, backbone.stage3
        self.fpn = FPN([64, 128, 256], 64)
        self.ssh1, self.ssh2, self.ssh3 = SSH(64, 64), SSH(64, 64), SSH(64, 64)
        self.ClassHead = make_class_head(fpn_num=3, inchannels=64)
        self.BboxHead = make_bbox_head(fpn_num=3, inchannels=64)
        self.LandmarkHead = make_landmark_head(fpn_num=3, inchannels=64)

    def forward(self, x):
        s1 = self.body.stage1(x)
        s2 = self.body.stage2(s1)
        s3 = self.body.stage3(s2)
        fpn = self.fpn([s1, s2, s3])
        feats = [self.ssh1(fpn[0]), self.ssh2(fpn[1]), self.ssh3(fpn[2])]
        loc = torch.cat([self.BboxHead[i](f) for i, f in enumerate(feats)], dim=1)
        conf = torch.cat([self.ClassHead[i](f) for i, f in enumerate(feats)], dim=1)
        landm = torch.cat([self.LandmarkHead[i](f) for i, f in enumerate(feats)], dim=1)
        return loc, torch.nn.functional.softmax(conf, dim=-1), landm


def export_retinaface(pth: Path, out: Path) -> Path:
    model = RetinaFaceMobile().eval()
    state = torch.load(pth, map_location="cpu", weights_only=False)
    state = {re.sub(r"^module\.", "", k): v for k, v in state.items()}
    model.load_state_dict(state, strict=True)
    target = out / "retinaface-mobile0.25.onnx"
    x = torch.rand(1, 3, 480, 640) * 255 - 117
    torch.onnx.export(model, x, str(target), opset_version=17, input_names=["input"], output_names=["loc", "conf", "landm"],
                      dynamic_axes={"input": {2: "h", 3: "w"}, "loc": {1: "n"}, "conf": {1: "n"}, "landm": {1: "n"}},
                      do_constant_folding=True, dynamo=False)
    with torch.no_grad():
        ref = [t.numpy() for t in model(x)]
    sess = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    for shape in ((480, 640), (360, 500)):
        xx = (torch.rand(1, 3, *shape) * 255 - 117).numpy()
        sess.run(None, {"input": xx})
    got = sess.run(None, {"input": x.numpy()})
    diff = max(float(np.abs(a - b).max()) for a, b in zip(ref, got))
    print(f"RetinaFace ONNX listo: diferencia máxima con PyTorch {diff:.6f}")
    assert diff < 1e-3
    return target


def main() -> int:
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "modelos").resolve()
    work = out / "_trabajo"
    work.mkdir(parents=True, exist_ok=True)
    weights = fetch(work)
    code(work)
    torch.manual_seed(0)
    g = export_gfpgan(weights["GFPGANv1.4.pth"], out)
    to_fp16(g, (np.random.default_rng(0).random((1, 3, 512, 512), dtype=np.float32) * 2 - 1))
    export_retinaface(weights["detection_mobilenet0.25_Final.pth"], out)
    if (work / "LICENSE-GFPGAN.txt").exists():
        (out / "LICENSE-GFPGAN.txt").write_bytes((work / "LICENSE-GFPGAN.txt").read_bytes())
    lines = [f"{sha256(f)}  {f.name}" for f in sorted(out.glob("*.onnx"))]
    (out / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n")
    for f in sorted(out.glob("*.*")):
        print(f"{f.name:32} {f.stat().st_size / 1e6:8.1f} MB")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
