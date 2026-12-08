"""1.6.0 «🕰️ Foto vieja»: encontrar rayones y polvo, rellenar (LaMa por pedazos), recuperar el color."""
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

import ecphotofix_engine as engine
import ecphotofix_oldphoto as O

EXE = Path(os.environ["ECPF_REALESRGAN"])


def old_photo(size=(600, 450), seed=4):
    """Foto «sepia» con textura, una grieta blanca y unas motitas de polvo."""
    rnd = np.random.default_rng(seed)
    w, h = size
    base = np.stack(np.meshgrid(np.linspace(90, 170, w), np.linspace(80, 150, h)), -1).mean(-1)
    base = base + rnd.normal(0, 3, (h, w))  # granito de la foto
    rgb = np.stack([base * 1.05 + 25, base * 0.85 + 10, base * 0.65], -1)  # tinte sepia
    im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8), "RGB")
    d = ImageDraw.Draw(im)
    d.line((0, h * 0.4, w, h * 0.45), fill=(252, 250, 248), width=max(6, w // 60))   # grieta (doblez)
    for xy in ((120, 300), (430, 120), (500, 380)):                           # polvo
        d.ellipse((xy[0] - 2, xy[1] - 2, xy[0] + 2, xy[1] + 2), fill=(20, 15, 12))
    return im


def restorer():
    det, lama = O.find_models(Path(os.environ["ECPF_OLD_MODELS"]))
    return O.OldPhotoRestorer(det, lama, lambda m: None)


def test_encuentra_la_grieta_y_el_polvo():
    img = old_photo()
    m = np.asarray(restorer().detect(img)) > 127
    assert m[int(450 * 0.425), 300] and m[300, 120] and m[120, 430]   # grieta y dos motitas
    assert not m[60, 60] and not m[400, 300]                            # foto sana
    assert m.mean() < 0.06


def test_rellena_solo_lo_danado_y_por_pedazos():
    img = old_photo((900, 700))  # más grande que 512: varios pedazos
    r = restorer()
    mask = r.detect(img)
    out = np.asarray(r.inpaint(img, mask)).astype(int)
    src = np.asarray(img).astype(int)
    m = np.asarray(mask) > 127
    y = int(700 * 0.425)
    assert np.abs(out[y, 450] - 128).max() <= 6                    # en la grieta: lo que dio «LaMa» (gris)
    far = ~np.asarray(mask.filter(__import__("PIL.ImageFilter", fromlist=["x"]).MaxFilter(9))) .astype(bool)
    assert (out[far] == src[far]).all()                            # lejos del daño: idéntico
    assert m.any()


def test_sin_lama_rellena_estirando_las_orillas():
    det, _lama = O.find_models(Path(os.environ["ECPF_OLD_MODELS"]))
    r = O.OldPhotoRestorer(det, None, lambda m: None)
    img = old_photo()
    out = np.asarray(r.inpaint(img, r.detect(img))).astype(int)
    y = int(450 * 0.425)
    around = (np.asarray(img).astype(int)[y - 12, 300] + np.asarray(img).astype(int)[y + 12, 300]) / 2
    assert np.abs(out[y, 300] - around).max() < 30                # parecido a lo que hay arriba y abajo, no blanco


def test_color_mas_contraste_y_menos_sepia():
    img = old_photo()
    out = O.restore_color(img)
    a, b = np.asarray(img, float), np.asarray(out, float)
    lum = lambda x: x @ [0.299, 0.587, 0.114]  # noqa: E731
    assert np.percentile(lum(b), 95) - np.percentile(lum(b), 5) > np.percentile(lum(a), 95) - np.percentile(lum(a), 5)
    tint = lambda x: x[..., 0].mean() - x[..., 2].mean()  # noqa: E731  rojo menos azul
    assert 0 < tint(b) < tint(a)   # menos sepia, pero sigue cálida (no azul)


def test_motor_vieja_completa(tmp_path):
    img = old_photo()
    img.save(tmp_path / "abuela.png")
    job = engine.Job()
    out = engine.enhance(EXE, tmp_path / "abuela.png", tmp_path / "w", "old", 2, job, lambda m: None, old=restorer())
    with Image.open(out) as res:
        r = np.asarray(res).astype(int)
        assert res.size == (1200, 900)
        y = int(900 * 0.425)
        assert r[y, 600].min() < 240   # la grieta blanca ya no está
    assert engine.DEFAULT_STRENGTH["old"] == 90 and engine.plan("old", 4) == engine.plan("photo", 4)


def test_no_toca_los_ojos():
    """Las pupilas son puntos oscuros, pero más grandes que el polvo: no se deben «limpiar»."""
    img = old_photo((600, 450), seed=7)
    d = ImageDraw.Draw(img)
    for cx in (260, 340):  # ojos de una cara de ~160 px de ancho
        d.ellipse((cx - 14, 200 - 8, cx + 14, 200 + 8), fill=(235, 225, 215))
        d.ellipse((cx - 6, 200 - 6, cx + 6, 200 + 6), fill=(25, 18, 15))
    m = np.asarray(restorer().detect(img)) > 127
    assert not m[200, 260] and not m[200, 340]


def test_cara_mezclada_en_foto_vieja(tmp_path):
    """En «Vieja» la cara rehecha se mezcla con la original (GFPGAN puede inventar a otra persona)."""
    import ecphotofix_faces as F
    from conftest import make_fake_face_models

    models = make_fake_face_models(tmp_path / "m")
    # «GFPGAN» que entrega todo blanco: con weight 0.55 la cara queda a medio camino, no blanca
    import onnx
    from onnx import TensorProto, helper, numpy_helper
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 512, 512])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 512, 512])
    nodes = [helper.make_node("Shape", ["input"], ["s"]),
             helper.make_node("ConstantOfShape", ["s"], ["output"], value=numpy_helper.from_array(np.array([1.0], np.float32), "v"))]
    onnx.save(helper.make_model(helper.make_graph(nodes, "blanco", [x], [y]), opset_imports=[helper.make_opsetid("", 17)], ir_version=8),
              str(tmp_path / "blanco.onnx"))
    fr = F.FaceRestorer(tmp_path / "blanco.onnx", models / "retinaface-mobile0.25.onnx", lambda m: None)
    fr.looks_right = lambda crop, restored: True
    gray = Image.new("RGB", (600, 500), (100, 100, 100))
    pts = np.array([[290, 230], [320, 230], [305, 245], [293, 262], [317, 262]], float)
    fr.detect = lambda img, threshold=0.8: [{"box": [270, 200, 340, 290], "score": 1.0, "points": pts}]
    full, half = gray.resize((1200, 1000)), gray.resize((1200, 1000))
    fr.enhance(gray, full, weight=1.0)
    fr.enhance(gray, half, weight=0.55)
    cf, ch = full.getpixel((610, 490))[0], half.getpixel((610, 490))[0]
    assert cf > 240 and 150 < ch < 210   # mezcla: 100 + 0.55·(255−100) ≈ 185


def test_vieja_en_el_servidor(tmp_path, fake_log):
    import subprocess
    import sys
    import time

    import test_server as T

    port = 8894
    env = dict(os.environ, ECPF_HOME=str(tmp_path / "home"), HOME=str(tmp_path / "user"))
    p = subprocess.Popen([sys.executable, str(T.SRC / "ecphotofix_server.py"), "--no-browser", "--stay", "--port", str(port)], env=env)
    old, T.PORT = T.PORT, port
    try:
        for _ in range(50):
            try:
                if T.call("/api/ping")[0] == 200:
                    break
            except OSError:
                time.sleep(0.1)
        assert T.call("/api/state")[1]["old_model"] is True and T.call("/api/info")[1]["old"] is True
        old_photo().save(tmp_path / "abuela.jpg", quality=92)
        image_id = T.upload(tmp_path / "abuela.jpg")[1]["id"]
        T.call("/api/set", {"id": image_id, "kind": "old"})
        im = T.im_state(image_id)
        assert im["kind"] == "old" and im["strength"] == 90
        T.call("/api/enhance", {"ids": [image_id]})
        assert T.wait_done(image_id)["status"] == "done"
    finally:
        T.PORT = old
        p.terminate()
        p.wait(5)
