"""Pruebas del motor (con el Real-ESRGAN de mentira)."""
import hashlib
import os
import random
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

import ecphotofix_engine as engine

EXE = Path(os.environ["ECPF_REALESRGAN"])


def make_photo(path: Path, size=(300, 200)) -> Path:
    rnd = random.Random(1)
    im = Image.new("RGB", size)
    im.putdata([(min(255, x + rnd.randint(0, 60)), min(255, y + rnd.randint(0, 60)), rnd.randint(40, 200))
                for y in range(size[1]) for x in range(size[0])])
    im.save(path, quality=80)
    return path


def make_logo(path: Path, size=(256, 256), alpha=False) -> Path:
    im = Image.new("RGBA" if alpha else "RGB", size, (0, 0, 0, 0) if alpha else "white")
    d = ImageDraw.Draw(im)
    d.ellipse((30, 30, 150, 150), fill=(230, 40, 80, 255))
    d.rectangle((120, 120, 230, 230), fill=(30, 120, 240, 255))
    d.text((40, 200), "EC", fill=(0, 0, 0, 255))
    im.save(path)
    return path


def log(_msg: str) -> None:
    pass


def test_detecta_foto_y_logo(tmp_path):
    assert engine.detect_kind(engine.open_image(make_photo(tmp_path / "f.jpg"))) == "photo"
    assert engine.detect_kind(engine.open_image(make_logo(tmp_path / "l.png"))) == "art"
    assert engine.detect_kind(engine.open_image(make_logo(tmp_path / "t.png", alpha=True))) == "art"


def test_escalas_segun_tamano():
    assert engine.allowed_scales(800, 600, "photo") == [4, 2]
    assert engine.auto_scale(800, 600, "photo") == 4
    assert engine.auto_scale(1600, 1200, "photo") == 2      # mediana: x2
    assert engine.allowed_scales(2500, 1000, "photo") == [2]
    assert engine.allowed_scales(3500, 1000, "photo") == []   # x2 de fotos pasa por x4: no cabe
    assert engine.allowed_scales(3500, 1000, "art") == [2]    # dibujos a x2 van directo
    assert engine.auto_scale(5000, 4000, "art") == 0


def test_plan_de_modelos():
    assert engine.plan("photo", 2) == ("realesrgan-x4plus", 4)
    assert engine.plan("photo", 4) == ("realesrgan-x4plus", 4)
    assert engine.plan("art", 2) == ("realesr-animevideov3-x2", 2)
    assert engine.plan("art", 4) == ("realesrgan-x4plus-anime", 4)


def test_mejora_x2_foto_y_no_toca_el_original(tmp_path, fake_log):
    src = make_photo(tmp_path / "foto.jpg")
    before = hashlib.sha256(src.read_bytes()).hexdigest()
    job = engine.Job()
    out = engine.enhance(EXE, src, tmp_path / "w", "photo", 2, job, log)
    with Image.open(out) as im:
        assert im.size == (600, 400)
    assert job.percent == 100 and job.device == "gpu"
    assert hashlib.sha256(src.read_bytes()).hexdigest() == before
    assert "-n realesrgan-x4plus -s 4" in fake_log.read_text()


def test_conserva_la_transparencia(tmp_path):
    src = make_logo(tmp_path / "logo.png", alpha=True)
    out = engine.enhance(EXE, src, tmp_path / "w", "art", 4, engine.Job(), log)
    with Image.open(out) as im:
        assert im.mode == "RGBA" and im.size == (1024, 1024)
        assert im.getpixel((5, 5))[3] < 10        # esquina transparente
        assert im.getpixel((360, 360))[3] > 245   # dentro del círculo, sólido


def test_respaldo_con_procesador(tmp_path, fake_log, monkeypatch):
    monkeypatch.setenv("FAKE_FAIL", "gpu")
    job = engine.Job()
    engine.enhance(EXE, make_photo(tmp_path / "f.png"), tmp_path / "w", "photo", 4, job, log)
    assert job.device == "cpu"
    assert "-g -1" in fake_log.read_text().splitlines()[-1]


def test_error_claro_si_todo_falla(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_FAIL", "all")
    with pytest.raises(engine.EngineError, match="tarjeta de video"):
        engine.enhance(EXE, make_photo(tmp_path / "f.png"), tmp_path / "w", "photo", 4, engine.Job(), log)


def test_gira_segun_exif(tmp_path):
    im = Image.new("RGB", (40, 20), "red")
    exif = Image.Exif()
    exif[0x0112] = 6  # girada 90°
    im.save(tmp_path / "cel.jpg", exif=exif)
    assert engine.open_image(tmp_path / "cel.jpg").size == (20, 40)


def test_archivo_que_no_es_imagen(tmp_path):
    (tmp_path / "x.jpg").write_bytes(b"no soy una imagen")
    with pytest.raises(engine.EngineError):
        engine.open_image(tmp_path / "x.jpg")


def test_guardar_nunca_sobrescribe(tmp_path):
    result = make_logo(tmp_path / "r.png", alpha=True)
    folder = tmp_path / "fotos"
    folder.mkdir()
    (folder / "foto-mejorada.png").write_bytes(b"ya existia")
    a = engine.save_result(result, folder, "foto.jpg", "png")
    b = engine.save_result(result, folder, "foto.jpg", "png")
    c = engine.save_result(result, folder, "foto.jpg", "jpg")
    d = engine.save_result(result, folder, "photo.jpg", "webp", "en")
    assert (folder / "foto-mejorada.png").read_bytes() == b"ya existia"
    assert [a.name, b.name, c.name, d.name] == ["foto-mejorada-2.png", "foto-mejorada-3.png", "foto-mejorada.jpg",
                                                "photo-enhanced.webp"]
    with Image.open(c) as im:
        assert im.mode == "RGB" and im.getpixel((2, 2)) == (255, 255, 255)  # transparente → blanco en JPG
