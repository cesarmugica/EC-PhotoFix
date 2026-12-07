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


def make_portrait(path: Path, gray=False, alpha=False) -> Path:
    """Como un retrato escaneado: mucho fondo blanco liso, un óvalo oscuro y la persona con textura."""
    rnd = random.Random(2)
    w, h = 300, 400
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    d.ellipse((20, 20, 280, 380), fill=(12, 10, 14))
    face = Image.new("RGB", (140, 220))
    face.putdata([(min(255, 150 + x // 3 + rnd.randint(-25, 25)), min(255, 110 + y // 6 + rnd.randint(-25, 25)), 80 + rnd.randint(-25, 25))
                  for y in range(220) for x in range(140)])
    im.paste(face, (80, 100))
    if gray:
        im = im.convert("L").convert("RGB")
    if alpha:
        im = im.convert("RGBA")
        mask = Image.new("L", (w, h), 0)
        ImageDraw.Draw(mask).ellipse((70, 90, 230, 330), fill=255)
        im.putalpha(mask)
    im.save(path, quality=85) if path.suffix == ".jpg" else im.save(path)
    return path


def test_no_confunde_fotos_con_fondo_liso_ni_en_blanco_y_negro(tmp_path):
    """1.0.1: un retrato con mucho fondo y una foto en blanco y negro salían como «dibujo» (de caricatura)."""
    assert engine.detect_kind(engine.open_image(make_portrait(tmp_path / "retrato.jpg"))) == "photo"
    assert engine.detect_kind(engine.open_image(make_portrait(tmp_path / "byn.jpg", gray=True))) == "photo"
    assert engine.detect_kind(engine.open_image(make_portrait(tmp_path / "recorte.png", alpha=True))) == "photo"
    im = engine.open_image(make_photo(tmp_path / "f.jpg")).convert("L").convert("RGB")
    assert engine.detect_kind(im) == "photo"


def test_logos_con_degradado_y_jpg_chico(tmp_path):
    im = Image.new("RGB", (400, 200), "white")
    d = ImageDraw.Draw(im)
    for x in range(400):
        d.line((x, 0, x, 60), fill=(x * 255 // 400, 80, 200))
    d.text((20, 100), "MI NEGOCIO", fill="black")
    d.ellipse((250, 90, 380, 190), fill=(20, 160, 60))
    assert engine.detect_kind(im) == "art"
    im.resize((200, 100)).save(tmp_path / "chico.jpg", quality=60)
    assert engine.detect_kind(engine.open_image(tmp_path / "chico.jpg")) == "art"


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
    """1.3.0: si la tarjeta falla en todo, se hace con onnxruntime en el procesador (no con «-g -1», que no existe)."""
    monkeypatch.setenv("FAKE_FAIL", "gpu")
    job = engine.Job()
    out = engine.enhance(EXE, make_photo(tmp_path / "f.png", (300, 200)), tmp_path / "w", "photo", 4, job, log)
    assert job.device == "cpu" and job.attempt_used == len(engine.ATTEMPTS) - 1
    assert all("-g" not in line for line in fake_log.read_text().splitlines())
    with Image.open(out) as im:
        assert im.size == (1200, 800)
    # el resultado del procesador va pedazo por pedazo sin dejar huecos: igual al original agrandado
    with Image.open(tmp_path / "f.png") as src:
        ref = src.convert("RGB").resize((1200, 800), Image.Resampling.NEAREST)
        with Image.open(out) as im:
            assert im.convert("RGB").tobytes() == ref.tobytes()


def test_procesador_para_dibujos_y_sin_modelos(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_FAIL", "gpu")
    job = engine.Job()
    engine.enhance(EXE, make_logo(tmp_path / "l.png"), tmp_path / "w", "art", 2, job, log)
    assert job.device == "cpu"
    monkeypatch.setenv("ECPF_CPU_MODELS", str(tmp_path / "nada"))
    with pytest.raises(engine.EngineError, match="tarjeta de video"):
        engine.enhance(EXE, make_photo(tmp_path / "f.png"), tmp_path / "w2", "photo", 4, engine.Job(), log)


def test_error_claro_si_todo_falla(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_FAIL", "all")
    monkeypatch.setenv("ECPF_CPU_MODELS", str(tmp_path / "nada"))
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


def test_resultado_negro_se_reintenta(tmp_path, fake_log, monkeypatch):
    """1.0.2: con algunas tarjetas Real-ESRGAN termina sin error pero entrega todo negro."""
    monkeypatch.setenv("FAKE_BLACK", "auto")  # negro con pedazos automáticos; bien con pedazos chicos
    job = engine.Job()
    out = engine.enhance(EXE, make_photo(tmp_path / "f.png"), tmp_path / "w", "photo", 4, job, log)
    assert job.device == "gpu" and "-t 128" in fake_log.read_text().splitlines()[-1] and job.attempt_used == 1
    assert not engine.broken_output(tmp_path / "f.png", out)
    monkeypatch.setenv("FAKE_BLACK", "all")  # negro con la tarjeta siempre: se hace con el procesador
    job = engine.Job()
    engine.enhance(EXE, make_photo(tmp_path / "g.png"), tmp_path / "w2", "photo", 4, job, log)
    assert job.device == "cpu"
    monkeypatch.setenv("ECPF_CPU_MODELS", str(tmp_path / "nada"))  # y sin procesador: error claro
    with pytest.raises(engine.EngineError):
        engine.enhance(EXE, make_photo(tmp_path / "h.png"), tmp_path / "w3", "photo", 4, engine.Job(), log)


def test_imagen_oscura_de_verdad_no_cuenta_como_falla(tmp_path):
    dark = Image.new("RGB", (100, 100), (3, 3, 3))
    dark.save(tmp_path / "noche.png")
    dark.resize((400, 400)).save(tmp_path / "noche4.png")
    assert not engine.broken_output(tmp_path / "noche.png", tmp_path / "noche4.png")


def test_intensidad_mezcla_con_el_original(tmp_path):
    """1.1.0: 100 = el resultado tal cual; 0 = el original agrandado normal; en medio, la mezcla."""
    src = make_photo(tmp_path / "f.png", (40, 30))
    result = Image.new("RGB", (160, 120), (255, 0, 0))
    base = engine.open_image(src).resize((160, 120), Image.Resampling.LANCZOS)
    assert engine.blend_strength(result, src, 100) is result
    assert engine.blend_strength(result, src, 0).tobytes() == base.tobytes()
    mid = engine.blend_strength(result, src, 50).getpixel((80, 60))
    b = base.getpixel((80, 60))
    assert abs(mid[0] - (b[0] + 255) / 2) <= 1 and abs(mid[2] - b[2] / 2) <= 1
    res = tmp_path / "r.png"
    result.save(res)
    out = engine.save_result(res, tmp_path, "f.png", "png", original=src, strength=0)
    with Image.open(out) as im:
        assert im.tobytes() == base.tobytes()


def test_empezar_en_el_intento_recordado(tmp_path, fake_log):
    """1.2.1: si la PC ya sabe que necesita pedazos chicos, no se tira trabajo en el intento rápido."""
    job = engine.Job()
    engine.enhance(EXE, make_photo(tmp_path / "f.png"), tmp_path / "w", "photo", 4, job, log, start=2)
    lines = fake_log.read_text().splitlines()
    assert len(lines) == 1 and "-t 64" in lines[0] and job.attempt == 1 and job.attempt_used == 2
