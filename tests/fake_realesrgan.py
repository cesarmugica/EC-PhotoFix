#!/usr/bin/env python3
"""Sustituto de realesrgan-ncnn-vulkan para las pruebas: mismas opciones, mismo avance («xx.xx%» en stderr).

FAKE_FAIL=gpu  → falla si no se pide el procesador (-g -1), para probar el respaldo.
FAKE_FAIL=all  → siempre falla.
FAKE_SLOW=seg  → tarda ese tiempo (para probar cancelar y la fila).
FAKE_BLACK=auto|gpu|all → entrega la imagen en negro (sin error), como algunas tarjetas.
"""
import os
import sys
import time

from PIL import Image

args = sys.argv[1:]
opt = {args[i]: args[i + 1] for i in range(0, len(args) - 1) if args[i].startswith("-")}
mode = os.environ.get("FAKE_FAIL", "")
if mode == "all" or (mode == "gpu" and opt.get("-g") != "-1"):
    print("vkCreateInstance failed -9", file=sys.stderr)
    sys.exit(255)
scale = int(opt.get("-s", "4"))
model = opt.get("-n", "")
assert os.path.isfile(os.path.join(opt["-m"], model + ".param")), f"falta el modelo {model}"
slow = float(os.environ.get("FAKE_SLOW", "0"))
for p in range(0, 101, 25):
    print(f"{p:.2f}%", file=sys.stderr, flush=True)
    time.sleep(slow / 5)
black = os.environ.get("FAKE_BLACK", "")
print("[0 Fake GPU 1.0]  queueC=1[1]  queueG=0[1]  queueT=2[1]", file=sys.stderr)
with Image.open(opt["-i"]) as im:
    out = im.convert("RGB").resize((im.width * scale, im.height * scale), Image.Resampling.BICUBIC)
    if black == "all" or (black == "gpu" and opt.get("-g") != "-1") or (black == "auto" and "-t" not in opt):
        out = Image.new("RGB", out.size, "black")  # lo que hacen algunas tarjetas: termina «bien» pero en negro
    out.save(opt["-o"])
with open(os.environ.get("FAKE_LOG", os.devnull), "a", encoding="utf-8") as f:
    f.write(" ".join(args) + "\n")
