"""Pruebas de la API: agregar, mejorar, guardar, quitar, seguridad, una sola copia."""
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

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
    assert call("/api/settings", {"format": "webp", "ui_language": "pt"})[1]["cfg"] == {"ui_language": "pt", "format": "webp"}
    assert call("/api/settings", {"format": "exe", "ui_language": "xx"})[1]["cfg"] == {"ui_language": "pt", "format": "webp"}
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
