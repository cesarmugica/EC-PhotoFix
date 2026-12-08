"""1.5.0 quitar el fondo: liso (degradados, huecos, tolerancia), IA, y fondo nuevo transparente/blanco/color."""
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw

import ecphotofix_background as B


def gradient_logo(path=None, size=(600, 400)):
    """Un aro rojo (con hueco) y un cuadro azul sobre un fondo que va de blanco a gris claro."""
    im = Image.new("RGB", size)
    d = ImageDraw.Draw(im)
    for y in range(size[1]):
        d.line((0, y, size[0], y), fill=(255 - y // 8, 255 - y // 8, 250 - y // 7))
    d.ellipse((60, 80, 260, 280), fill=(230, 40, 80))
    d.ellipse((110, 130, 210, 230), fill=(252, 250, 246))
    d.rectangle((320, 120, 540, 300), fill=(30, 120, 240))
    if path:
        im.save(path)
    return im


def at(mask, img, xy):
    """Valor de la máscara en un punto de la imagen original."""
    return mask.resize(img.size).getpixel(xy)


def test_liso_quita_el_degradado_y_respeta_la_figura():
    img = gradient_logo()
    mask, old, used = B.make_mask(img, "auto", 50, False, None)
    assert used == "flat"
    for xy in ((5, 5), (590, 390), (300, 20), (580, 200)):      # fondo (también donde ya es gris)
        assert at(mask, img, xy) < 10, xy
    for xy in ((80, 180), (430, 210), (160, 95)):              # aro y cuadro
        assert at(mask, img, xy) > 245, xy
    assert at(mask, img, (160, 180)) > 245                     # sin «huecos», el centro del aro se queda


def test_huecos():
    img = gradient_logo()
    mask, _old, _used = B.make_mask(img, "flat", 50, True, None)
    assert at(mask, img, (160, 180)) < 10      # el centro de la «O» también se quita
    assert at(mask, img, (80, 180)) > 245


def test_tolerancia_baja_no_se_pasa():
    """Con muy poca tolerancia, el fondo que se va oscureciendo deja de contar como fondo (no se lo «come» todo)."""
    img = gradient_logo()
    low, _o, _u = B.make_mask(img, "flat", 0, False, None)
    high, _o, _u = B.make_mask(img, "flat", 100, False, None)
    assert (np.asarray(low) > 128).mean() >= (np.asarray(high) > 128).mean()


def test_orilla_sin_rayita():
    """La orilla queda a medias (transparente gradual), no como un borde duro del color del fondo."""
    img = gradient_logo()
    mask, old, _u = B.make_mask(img, "flat", 50, False, None)
    out = np.asarray(B.apply(img, mask, old, "#000000")).astype(int)
    # sobre negro, alrededor del cuadro azul no debe quedar una línea clara (fondo viejo)
    ring = out[110:118, 330:530]
    assert ring.max() < 120


def test_ia_con_modelo_sustituto():
    ai = B.AIRemover(Path(os.environ["ECPF_BG_MODEL"]))
    img = Image.new("RGB", (300, 200), (0, 60, 30))
    ImageDraw.Draw(img).ellipse((100, 50, 200, 150), fill=(250, 30, 30))
    for i in range(0, 300, 7):  # fondo con rayas: no es liso → en «auto» va a la IA
        ImageDraw.Draw(img).line((i, 0, i - 80, 200), fill=(0, 120 + i % 120, 200 - i % 90), width=2)
    ImageDraw.Draw(img).ellipse((100, 50, 200, 150), fill=(250, 30, 30))
    mask, old, used = B.make_mask(img, "auto", 50, False, ai)
    assert used == "ai"
    assert at(mask, img, (150, 100)) > 245 and at(mask, img, (20, 20)) < 10
    with pytest.raises(RuntimeError, match="Falta el modelo"):
        B.make_mask(img, "ai", 50, False, None)


def test_fondo_nuevo_transparente_blanco_color():
    img = gradient_logo()
    mask, old, _u = B.make_mask(img, "flat", 50, True, None)
    t = B.apply(img, mask, old, "transparent")
    assert t.mode == "RGBA" and t.getpixel((5, 5))[3] == 0 and t.getpixel((430, 210))[3] == 255
    assert t.getpixel((430, 210))[:3] == (30, 120, 240)
    w = B.apply(img, mask, old, "white")
    assert w.mode == "RGB" and w.getpixel((5, 395)) == (255, 255, 255) and w.getpixel((160, 180)) == (255, 255, 255)
    c = B.apply(img, mask, old, "#ff8fc8")
    assert c.getpixel((590, 390)) == (255, 143, 200) and c.getpixel((80, 180)) == (230, 40, 80)


def test_por_franjas_en_imagen_grande_y_con_transparencia_propia():
    """La imagen mejorada es más grande que la máscara (se agranda) y puede traer su propia transparencia."""
    img = gradient_logo()
    mask, old, _u = B.make_mask(img, "flat", 50, False, None)
    big = img.resize((1800, 1200)).convert("RGBA")
    a = Image.new("L", big.size, 255)
    ImageDraw.Draw(a).rectangle((1000, 360, 1100, 900), fill=0)  # un pedazo ya transparente desde antes
    big.putalpha(a)
    out = B.apply(big, mask, old, "transparent")
    assert out.size == (1800, 1200)
    assert out.getpixel((1050, 600))[3] == 0 and out.getpixel((1300, 630))[3] == 255


def test_imagenes_desde_numpy_se_pueden_pintar():
    """Pillow 13: una imagen hecha desde numpy es de solo lectura; floodfill no haría nada (lo que pasó en 1.5.0)."""
    img = Image.new("RGB", (80, 60), "white")
    ImageDraw.Draw(img).rectangle((20, 15, 60, 45), fill="black")
    mask, _o, used = B.make_mask(img, "flat", 50, False, None)
    assert used == "flat" and at(mask, img, (2, 2)) < 10 and at(mask, img, (40, 30)) > 245
