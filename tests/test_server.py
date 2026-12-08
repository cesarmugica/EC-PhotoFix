"""Pruebas de la API: agregar, mejorar, guardar, quitar, seguridad, una sola copia."""
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pytest

from test_engine import make_logo, make_photo

SRC = Path(__file__).resolve().parent.parent / "src"
PORT = 8897


def call(path, body=None, headers=None, data=None, method=None):
    h = {"Content-Type": "application/json"} if body is not None else {}
    h.update(headers or {})
    payload = json.dumps(body).encode() if body is not None else data
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=payload, headers=h, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            raw = r.read()
            return r.status, (json.loads(raw) if r.headers.get_content_type() == "application/json" else raw)
    except urllib.error.HTTPError as e:
        raw = e.read()
        try:
            return e.code, json.loads(raw)
        except ValueError:
            return e.code, raw


def upload(path: Path, name=None):
    return call("/api/upload", data=path.read_bytes(), method="POST",
                headers={"X-EC": "1", "X-File-Name": name or path.name, "Content-Type": "application/octet-stream"})


def im_state(image_id):
    return next(i for i in call("/api/state")[1]["images"] if i["id"] == image_id)


def wait_done(image_id, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        st = call("/api/state")[1]
        im = next(i for i in st["images"] if i["id"] == image_id)
        if im["status"] not in ("queued", "working"):
            return im
        time.sleep(0.2)
    raise AssertionError("no terminó")


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    env = dict(os.environ)
    env["ECPF_HOME"] = str(tmp_path_factory.mktemp("home"))
    env["HOME"] = str(tmp_path_factory.mktemp("userhome"))  # «Imágenes» de prueba
    p = subprocess.Popen([sys.executable, str(SRC / "ecphotofix_server.py"), "--no-browser", "--stay", "--port", str(PORT)],
                         env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    for _ in range(50):
        try:
            if call("/api/ping")[0] == 200:
                break
        except OSError:
            time.sleep(0.1)
    yield env
    p.terminate()
    p.wait(5)


def test_info_y_pagina(server):
    st, info = call("/api/info")
    assert st == 200 and info["engine"] is True and info["version"]
    st, html = call("/")
    assert st == 200 and b"EC-PhotoFix" in html


def test_flujo_completo(server, tmp_path):
    src = make_photo(tmp_path / "mi foto.jpg")
    original = src.read_bytes()
    st, r = upload(src, "mi%20foto.jpg")
    assert st == 200, r
    image_id = r["id"]
    im = next(i for i in call("/api/state")[1]["images"] if i["id"] == image_id)
    assert im["name"] == "mi foto.jpg" and im["kind"] == "photo" and im["scale"] == 4 and im["status"] == "ready"
    assert call("/api/enhance", {"ids": [image_id]})[1]["queued"] == 1
    im = wait_done(image_id)
    assert im["status"] == "done" and im["has_result"]
    st, png = call(f"/img/{image_id}/result")
    assert st == 200 and png[:4] == b"\x89PNG"
    st, r = call("/api/save", {"ids": [image_id]})
    saved = Path(r["saved"][0]["path"])
    assert saved.name == "mi foto-mejorada.png" and saved.parent.name == "EC-PhotoFix" and saved.is_file()
    assert src.read_bytes() == original  # el original no se toca
    # Intensidad: no vuelve a mejorar; la siguiente guardada sale distinta
    assert im_state(image_id)["strength"] == 75
    call("/api/set", {"id": image_id, "strength": 30})
    im = im_state(image_id)
    assert im["strength"] == 30 and im["has_result"] and im["status"] == "done"
    saved2 = Path(call("/api/save", {"ids": [image_id]})[1]["saved"][0]["path"])
    assert saved2.name == "mi foto-mejorada-2.png" and saved2.read_bytes() != saved.read_bytes()
    # Cambiar el tipo deja la imagen lista para mejorarse otra vez (la ventana la vuelve a mandar sola)
    call("/api/set", {"id": image_id, "kind": "art"})
    im = next(i for i in call("/api/state")[1]["images"] if i["id"] == image_id)
    assert im["status"] == "ready" and not im["has_result"] and im["kind"] == "art" and im["strength"] == 100
    # Quitar de la lista: no borra lo guardado
    call("/api/remove", {"ids": [image_id]})
    assert all(i["id"] != image_id for i in call("/api/state")[1]["images"])
    assert saved.is_file()


def test_logo_x2_y_escala_no_permitida(server, tmp_path):
    r = upload(make_logo(tmp_path / "logo.png", alpha=True))[1]
    im = next(i for i in call("/api/state")[1]["images"] if i["id"] == r["id"])
    assert im["kind"] == "art"
    call("/api/set", {"id": r["id"], "scale": 2})
    call("/api/set", {"id": r["id"], "scale": 3})  # no existe: se ignora
    im = next(i for i in call("/api/state")[1]["images"] if i["id"] == r["id"])
    assert im["scale"] == 2


def test_no_es_imagen(server, tmp_path):
    (tmp_path / "nota.txt").write_text("hola")
    st, r = upload(tmp_path / "nota.txt")
    assert st == 400 and "imagen" in r["error"]
    (tmp_path / "falsa.jpg").write_bytes(b"hola")
    st, r = upload(tmp_path / "falsa.jpg")
    assert st == 400 and "abrir" in r["error"]


def test_seguridad(server, tmp_path):
    src = make_photo(tmp_path / "f.jpg")
    # sin el encabezado propio (lo que mandaría otra página web)
    st, _ = call("/api/upload", data=src.read_bytes(), method="POST", headers={"Content-Type": "application/octet-stream"})
    assert st == 403
    # desde otra página
    st, _ = call("/api/settings", {"format": "jpg"}, headers={"Origin": "https://malo.example"})
    assert st == 403
    # sin JSON
    st, _ = call("/api/settings", data=b"format=jpg", method="POST", headers={"Content-Type": "application/x-www-form-urlencoded"})
    assert st == 415
    # nombre de host raro (DNS rebinding)
    st, _ = call("/api/state", headers={"Host": "malo.example"})
    assert st == 403
    # rutas inventadas
    assert call("/img/../ecphotofix_server.py")[0] == 404
    assert call("/img/zzzzzzzzzzzz/result")[0] == 404


def test_ajustes_se_guardan(server):
    cfg = call("/api/settings", {"format": "webp", "ui_language": "pt"})[1]["cfg"]
    assert (cfg["ui_language"], cfg["format"]) == ("pt", "webp")
    cfg = call("/api/settings", {"format": "exe", "ui_language": "xx", "gpu_attempt": 3})[1]["cfg"]
    assert (cfg["ui_language"], cfg["format"], cfg["gpu_attempt"]) == ("pt", "webp", 0)  # la ventana no cambia el intento
    assert call("/api/settings", {"device": "cpu"})[1]["cfg"]["device"] == "cpu"
    assert call("/api/settings", {"device": "nube"})[1]["cfg"]["device"] == "cpu"  # valor raro: se ignora
    call("/api/settings", {"device": "auto"})
    st, html = call("/")
    assert b'<html lang="pt">' in html
    call("/api/settings", {"format": "png", "ui_language": "es"})


def test_segunda_copia_no_arranca_otra(server):
    """Si ya hay una abierta y responde, la segunda solo muestra la ventana y se sale."""
    env = dict(server)
    r = subprocess.run([sys.executable, str(SRC / "ecphotofix_server.py"), "--no-browser", "--port", str(PORT)], env=env,
                       timeout=20, capture_output=True)
    assert r.returncode == 0
    assert call("/api/ping")[0] == 200


def test_recuerda_el_intento_que_funciona(tmp_path, fake_log):
    """1.2.1: con una tarjeta que entrega negro en el modo rápido, la segunda imagen ya empieza con pedazos medianos."""
    global PORT
    env = dict(os.environ, ECPF_HOME=str(tmp_path / "home"), HOME=str(tmp_path / "user"), FAKE_BLACK="auto")
    old, PORT = PORT, 8896
    p = subprocess.Popen([sys.executable, str(SRC / "ecphotofix_server.py"), "--no-browser", "--stay", "--port", str(PORT)], env=env)
    try:
        for _ in range(50):
            try:
                if call("/api/ping")[0] == 200:
                    break
            except OSError:
                time.sleep(0.1)
        a = upload(make_photo(tmp_path / "a.jpg"))[1]["id"]
        call("/api/enhance", {"ids": [a]})
        assert wait_done(a)["status"] == "done"
        assert len(fake_log.read_text().splitlines()) == 2  # rápido (negro) + medianos
        cfg = json.loads((tmp_path / "home" / "config.json").read_text())
        assert cfg["gpu_attempt"] == 1
        b = upload(make_photo(tmp_path / "b.jpg"))[1]["id"]
        call("/api/enhance", {"ids": [b]})
        assert wait_done(b)["status"] == "done"
        lines = fake_log.read_text().splitlines()
        assert len(lines) == 3 and "-t 128" in lines[-1]  # la segunda, a la primera
    finally:
        PORT = old
        p.terminate()
        p.wait(5)


def test_usar_procesador_o_tarjeta(tmp_path, fake_log):
    """1.3.1 «Usar»: Procesador nunca toca la tarjeta; Tarjeta empieza con ella aunque Automático haya aprendido otra cosa."""
    global PORT
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.json").write_text(json.dumps({"gpu_attempt": 2, "device": "cpu"}))
    env = dict(os.environ, ECPF_HOME=str(home), HOME=str(tmp_path / "user"))
    old, PORT = PORT, 8895
    p = subprocess.Popen([sys.executable, str(SRC / "ecphotofix_server.py"), "--no-browser", "--stay", "--port", str(PORT)], env=env)
    try:
        for _ in range(50):
            try:
                if call("/api/ping")[0] == 200:
                    break
            except OSError:
                time.sleep(0.1)
        a = upload(make_photo(tmp_path / "a.jpg"))[1]["id"]
        call("/api/enhance", {"ids": [a]})
        im = wait_done(a)
        assert im["status"] == "done" and im["device"] == "cpu"
        assert fake_log.read_text() == ""  # Real-ESRGAN con la tarjeta no se corrió
        call("/api/settings", {"device": "gpu"})
        b = upload(make_photo(tmp_path / "b.jpg"))[1]["id"]
        call("/api/enhance", {"ids": [b]})
        assert wait_done(b)["device"] == "gpu"
        assert "-t" not in fake_log.read_text().splitlines()[0].split()  # empezó con pedazos automáticos, no con lo aprendido (-t 64)
        assert json.loads((home / "config.json").read_text())["gpu_attempt"] == 2  # y no cambió lo aprendido
    finally:
        PORT = old
        p.terminate()
        p.wait(5)


def test_mejorar_otra_vez_rehace_desde_cero(server, tmp_path, fake_log):
    """1.4.0: ✨ Mejorar en una ya mejorada la rehace con los ajustes de ahora (no reutiliza lo de Real-ESRGAN)."""
    image_id = upload(make_photo(tmp_path / "x.jpg"))[1]["id"]
    assert im_state(image_id)["status"] == "ready"  # agregar no la mejora sola
    time.sleep(0.5)
    assert im_state(image_id)["status"] == "ready" and fake_log.read_text() == ""
    call("/api/enhance", {"ids": [image_id]})
    wait_done(image_id)
    assert call("/api/enhance", {"ids": [image_id]})[1]["queued"] == 0  # sin «again» no se repite
    assert call("/api/enhance", {"ids": [image_id], "again": True})[1]["queued"] == 1
    im = wait_done(image_id)
    assert im["status"] == "done" and im["version"] == 2
    assert len(fake_log.read_text().splitlines()) == 2


def test_formatos(server, tmp_path):
    """1.4.0: se abren WebP, AVIF, TIFF, BMP, GIF, ICO, TGA, JPEG 2000, PCX, PPM, QOI, DDS y JFIF."""
    from PIL import Image, features

    im = Image.new("RGB", (64, 64), (200, 80, 20))  # cuadrada: los .ico siempre son cuadrados
    fmts = {"webp": "WEBP", "tif": "TIFF", "bmp": "BMP", "gif": "GIF", "ico": "ICO", "tga": "TGA", "jp2": "JPEG2000",
            "pcx": "PCX", "ppm": "PPM", "qoi": "QOI", "dds": "DDS", "jfif": "JPEG"}
    if features.check("avif"):
        fmts["avif"] = "AVIF"
    for ext, fmt in fmts.items():
        path = tmp_path / f"img.{ext}"
        im.save(path, fmt)
        st, r = upload(path)
        assert st == 200, (ext, r)
        got = im_state(r["id"])
        assert (got["width"], got["height"]) == (64, 64), ext
    info = call("/api/info")[1]
    assert {".avif", ".webp", ".psd", ".heic"} <= set(info["exts"])


def wait_bg(image_id, timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        im = im_state(image_id)
        if im["bg_state"] in ("ready", "error"):
            return im
        time.sleep(0.1)
    raise AssertionError("no terminó de buscar el fondo")


def test_quitar_fondo(server, tmp_path):
    """1.5.0: quitar el fondo y guardarlo transparente, blanco o de color (y JPG + transparente → PNG)."""
    from PIL import Image

    from test_background import gradient_logo

    gradient_logo(tmp_path / "logo.png")
    image_id = upload(tmp_path / "logo.png")[1]["id"]
    assert im_state(image_id)["bg"]["mode"] == "keep"
    call("/api/set", {"id": image_id, "bg": {"mode": "remove", "method": "flat", "holes": True, "tol": 999, "fill": "rojo"}})
    im = wait_bg(image_id)
    assert im["bg_state"] == "ready" and im["bg_used"] == "flat"
    assert im["bg"] == {"mode": "remove", "method": "flat", "tol": 100, "holes": True, "fill": "transparent"}  # lo raro se ignora
    st, png = call(f"/img/{image_id}/mask")
    assert st == 200 and png[:4] == b"\x89PNG"
    call("/api/enhance", {"ids": [image_id]})
    wait_done(image_id)
    saved = Path(call("/api/save", {"ids": [image_id], "format": "jpg"})[1]["saved"][0]["path"])
    assert saved.suffix == ".png"  # transparente no cabe en JPG
    with Image.open(saved) as out:
        assert out.mode == "RGBA" and out.getpixel((10, 10))[3] == 0 and out.getpixel((430 * 2, 210 * 2))[3] == 255
    version = im_state(image_id)["bg_version"]
    call("/api/set", {"id": image_id, "bg": {"fill": "#00FF00"}})  # solo el color: no se vuelve a buscar el fondo
    assert im_state(image_id)["bg_version"] == version and im_state(image_id)["bg"]["fill"] == "#00ff00"
    saved = Path(call("/api/save", {"ids": [image_id], "format": "jpg"})[1]["saved"][0]["path"])
    with Image.open(saved) as out:
        r, g, b = out.getpixel((10, 10))
        assert saved.suffix == ".jpg" and g > 230 and r < 30 and b < 30
    call("/api/set", {"id": image_id, "bg": {"mode": "keep"}})
    saved = Path(call("/api/save", {"ids": [image_id], "format": "png"})[1]["saved"][0]["path"])
    with Image.open(saved) as out:
        assert out.getpixel((10, 10))[:3][0] > 200  # se conservó el fondo original (claro)


def test_retocar_deshacer_y_guardar(server, tmp_path):
    """1.7.0: el retoque cambia la mejorada y la copia para la Intensidad; ↶ Deshacer; al guardar no «regresa» la motita."""
    from PIL import Image

    from test_retouch import spotted

    spotted().save(tmp_path / "piel.png")
    image_id = upload(tmp_path / "piel.png")[1]["id"]
    assert call("/api/retouch", {"id": image_id, "tool": "heal", "points": [[0.25, 1 / 3]], "radius": 0.03})[0] == 400  # sin mejorar
    call("/api/enhance", {"ids": [image_id]})
    wait_done(image_id)
    v0 = im_state(image_id)["version"]
    from io import BytesIO
    before = np.asarray(Image.open(BytesIO(call(f"/img/{image_id}/result")[1])).convert("RGB"))
    k = before.shape[1] // 400                       # cuánto se agrandó
    assert before[100 * k, 100 * k].max() < 60       # la motita sigue ahí antes de retocar
    st, r = call("/api/retouch", {"id": image_id, "tool": "clone", "points": [[0.25, 1 / 3]], "radius": 0.03})
    assert st == 400 and "Alt" in r["error"]   # clonador sin origen
    assert call("/api/retouch", {"id": image_id, "tool": "heal", "points": [[0.25, 1 / 3]], "radius": 0.03})[0] == 200
    im = im_state(image_id)
    assert im["retouches"] == 1 and im["version"] == v0 + 1
    st, res = call(f"/img/{image_id}/result")
    st2, base = call(f"/img/{image_id}/base")
    from io import BytesIO
    r_img, b_img = Image.open(BytesIO(res)).convert("RGB"), Image.open(BytesIO(base)).convert("RGB")
    assert np.asarray(r_img)[100 * k, 100 * k].min() > 60   # donde estaba la motita: ya no es oscuro
    assert np.asarray(b_img)[100, 100].min() > 60   # también en la copia para mezclar
    call("/api/set", {"id": image_id, "strength": 30})
    saved = Path(call("/api/save", {"ids": [image_id]})[1]["saved"][0]["path"])
    with Image.open(saved) as out:
        assert np.asarray(out.convert("RGB"))[100 * k, 100 * k].min() > 60   # la motita (oscura) no regresa con la Intensidad baja
    call("/api/undo", {"id": image_id})
    im = im_state(image_id)
    assert im["retouches"] == 0 and im["version"] == v0 + 2
    st, res = call(f"/img/{image_id}/result")
    assert np.asarray(Image.open(BytesIO(res)).convert("RGB"))[100 * k, 100 * k].max() < 60   # regresó la motita
    # volver a mejorar borra los retoques
    call("/api/retouch", {"id": image_id, "tool": "heal", "points": [[0.25, 1 / 3]], "radius": 0.03})
    call("/api/enhance", {"ids": [image_id], "again": True})
    assert wait_done(image_id)["retouches"] == 0


def test_tarjeta_preferente_y_restablecer(server):
    """3.8.1: casilla «Usar preferentemente la tarjeta de video» (apagada de inicio) y «↺ Restablecer ajustes»."""
    cfg = call("/api/state")[1]["cfg"]
    assert cfg["prefer_gpu"] is False and cfg["device"] == "auto"
    cfg = call("/api/settings", {"prefer_gpu": True, "format": "webp", "device": "gpu"})[1]["cfg"]
    assert cfg["prefer_gpu"] is True and cfg["format"] == "webp"
    assert call("/api/settings", {"prefer_gpu": "sí"})[1]["cfg"]["prefer_gpu"] is True   # lo raro se ignora
    cfg = call("/api/settings", {"reset": True})[1]["cfg"]
    assert (cfg["prefer_gpu"], cfg["format"], cfg["device"]) == (False, "png", "auto")
    assert cfg["ui_language"] == call("/api/state")[1]["cfg"]["ui_language"]   # el idioma no se toca


def test_retoque_deshacer_exacto_y_sin_copias(server, tmp_path):
    """3.8.2: Deshacer deja la imagen igualita y no se juntan copias completas por cada toque."""
    from io import BytesIO

    from PIL import Image

    from test_retouch import spotted

    spotted().save(tmp_path / "piel2.png")
    image_id = upload(tmp_path / "piel2.png")[1]["id"]
    call("/api/enhance", {"ids": [image_id]})
    wait_done(image_id)
    first = np.asarray(Image.open(BytesIO(call(f"/img/{image_id}/result")[1])).convert("RGB"))
    for i in range(3):
        assert call("/api/retouch", {"id": image_id, "tool": "clone", "points": [[0.2 + 0.1 * i, 0.5]], "radius": 0.03,
                                     "offset": [0.1, 0]})[0] == 200
    work = Path(server["ECPF_HOME"])
    fulls = [p for p in work.rglob("*") if p.parent.name.startswith(("retoque", "deshacer")) and p.suffix in (".bmp", ".png")
             and not p.name.endswith("-antes.png") and image_id in str(p)]
    assert len(fulls) == 2   # solo la actual (mejorada y copia para la Intensidad)
    for _ in range(3):
        call("/api/undo", {"id": image_id})
    back = np.asarray(Image.open(BytesIO(call(f"/img/{image_id}/result")[1])).convert("RGB"))
    assert np.array_equal(first, back) and im_state(image_id)["retouches"] == 0
