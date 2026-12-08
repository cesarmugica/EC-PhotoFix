"""1.7.0 retoque a mano: 🩹 Corrector y 🎯 Clonador (motor y servidor)."""
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

import ecphotofix_oldphoto as O
import ecphotofix_retouch as rt


def spotted(size=(400, 300)):
    """Fondo «piel» parejo con una motita oscura en (100, 100) y un cuadro azul en la derecha."""
    im = Image.new("RGB", size, (210, 170, 150))
    d = ImageDraw.Draw(im)
    d.ellipse((94, 94, 106, 106), fill=(20, 15, 10))
    d.rectangle((300, 50, 360, 110), fill=(30, 80, 220))
    return im


def test_trazo_valido_y_mascara():
    pts, r = rt.clean_stroke([[0.25, 0.33], [0.3, 0.33]], 0.02)
    m = np.asarray(rt.stroke_mask((400, 300), pts, r)) > 127
    assert m[100, 100] and m[100, 120] and not m[10, 10]
    for bad in ([], [[0.1]], [[5, 5]]):
        with pytest.raises(ValueError):
            rt.clean_stroke(bad, 0.02)
    with pytest.raises(ValueError):
        rt.clean_stroke([[0.1, 0.1]], 2)


def test_corrector_quita_la_motita_sin_lama():
    out = rt.heal(spotted(), [[0.25, 1 / 3]], 0.03, None)   # sin LaMa: estira desde las orillas
    assert np.abs(np.asarray(out)[100, 100].astype(int) - [210, 170, 150]).max() < 12
    assert out.getpixel((330, 80)) == (30, 80, 220)          # lo demás, igual


def test_corrector_con_lama():
    det, lama = O.find_models(Path(os.environ["ECPF_OLD_MODELS"]))
    out = rt.heal(spotted(), [[0.25, 1 / 3]], 0.03, O.OldPhotoRestorer(det, lama, lambda m: None))
    assert np.abs(np.asarray(out)[100, 100].astype(int) - 128).max() <= 6   # lo que dio «LaMa» (gris)


def test_clonador_copia_del_origen():
    # pintar sobre la motita copiando de 50 px a la izquierda (piel limpia)
    out = rt.clone(spotted(), [[0.25, 1 / 3]], 0.03, (-50 / 400, 0))
    assert np.abs(np.asarray(out)[100, 100].astype(int) - [210, 170, 150]).max() < 3
    # y copiar el cuadro azul sobre la piel (origen a la derecha)
    out = rt.clone(spotted(), [[0.5, 80 / 300]], 0.03, (130 / 400, 0))
    assert out.getpixel((200, 80))[2] > 200


def test_conserva_la_transparencia():
    im = spotted().convert("RGBA")
    a = Image.new("L", im.size, 255)
    ImageDraw.Draw(a).rectangle((0, 0, 50, 50), fill=0)
    im.putalpha(a)
    out = rt.heal(im, [[0.25, 1 / 3]], 0.03, None)
    assert out.mode == "RGBA" and out.getpixel((10, 10))[3] == 0 and out.getpixel((200, 200))[3] == 255


def test_foto_grande_rapido_y_solo_el_pedazo():
    """3.8.2: en una foto de 12 MP solo se trabaja el pedazo del trazo (antes: la foto entera, 30–90 s)."""
    import time

    rng = np.random.default_rng(1)
    big = Image.fromarray((rng.random((3000, 4000, 3)) * 255).astype(np.uint8))
    pts = [[0.3, 0.3], [0.32, 0.31]]
    for f in (lambda: rt.heal_box(big, pts, 0.018, None), lambda: rt.clone_box(big, pts, 0.018, (-0.05, 0))):
        t = time.time()
        out, box = f()
        assert time.time() - t < 5
        x0, y0, x1, y1 = box
        assert (x1 - x0) * (y1 - y0) < 0.05 * 4000 * 3000         # un pedazo, no la foto
        a, b = np.asarray(big).copy(), np.asarray(out).copy()
        assert not np.array_equal(a[y0:y1, x0:x1], b[y0:y1, x0:x1])   # sí cambió donde se pintó
        a[y0:y1, x0:x1] = 0
        b[y0:y1, x0:x1] = 0
        assert np.array_equal(a, b)                                 # y nada más


def test_pedazo_en_la_orilla():
    im = spotted()
    for pts in ([[0.0, 0.0]], [[1.0, 1.0]], [[0.99, 0.01]]):
        out, (x0, y0, x1, y1) = rt.heal_box(im, pts, 0.03, None)
        assert 0 <= x0 < x1 <= 400 and 0 <= y0 < y1 <= 300 and out.size == im.size
        out, box = rt.clone_box(im, pts, 0.03, (0.2, 0.2))
        assert out.size == im.size
