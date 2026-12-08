"""Pruebas de la ventana con Playwright (Chromium, como Edge): arrastrar, mejorar sola, comparar, guardar, quitar, idioma."""
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

from test_engine import make_logo, make_photo

pw = pytest.importorskip("playwright.sync_api")
SRC = Path(__file__).resolve().parent.parent / "src"
PORT = 8898
URL = f"http://127.0.0.1:{PORT}/"
SHOTS = Path(os.environ.get("ECPF_SHOTS", "/tmp/ecpf-shots"))

DROP_JS = """async ([files]) => {
  const dt = new DataTransfer();
  for (const [name, b64, type] of files) {
    const bin = Uint8Array.from(atob(b64), c => c.charCodeAt(0));
    dt.items.add(new File([bin], name, {type}));
  }
  for (const ev of ['dragenter', 'dragover', 'drop'])
    window.dispatchEvent(new DragEvent(ev, {dataTransfer: dt, bubbles: true, cancelable: true}));
}"""


def b64(path: Path) -> str:
    import base64

    return base64.b64encode(path.read_bytes()).decode()


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    env = dict(os.environ)
    env["ECPF_HOME"] = str(tmp_path_factory.mktemp("home"))
    env["HOME"] = str(tmp_path_factory.mktemp("userhome"))
    env["FAKE_SLOW"] = "1.5"  # que se alcance a ver el avance
    from conftest import make_fake_face_models
    env["ECPF_FACE_MODELS"] = str(make_fake_face_models(tmp_path_factory.mktemp("caras")))  # con «🙂 Persona»
    p = subprocess.Popen([sys.executable, str(SRC / "ecphotofix_server.py"), "--no-browser", "--stay", "--port", str(PORT)], env=env)
    for _ in range(50):
        try:
            urllib.request.urlopen(URL + "api/ping", timeout=1)
            break
        except OSError:
            time.sleep(0.1)
    yield env
    p.terminate()
    p.wait(5)


@pytest.fixture
def page(app):
    SHOTS.mkdir(parents=True, exist_ok=True)
    with pw.sync_playwright() as p:
        browser = p.chromium.launch()
        pg = browser.new_page(viewport={"width": 1240, "height": 820}, bypass_csp=True)  # solo para wait_for_function
        errors = []
        pg.on("pageerror", lambda e: errors.append(str(e)))
        pg.on("dialog", lambda d: errors.append("diálogo del navegador: " + d.message))  # nunca alert/confirm
        pg.goto(URL)
        yield pg
        assert not errors, errors
        browser.close()


def test_flujo_en_la_ventana(app, page, tmp_path):
    page.screenshot(path=str(SHOTS / "1-vacia.png"))
    assert page.is_visible("text=Arrastra aquí tus imágenes")
    photo = make_photo(tmp_path / "playa.jpg", (320, 240))
    logo = make_logo(tmp_path / "logo.png", alpha=True)
    page.evaluate(DROP_JS, [[["playa.jpg", b64(photo), "image/jpeg"], ["logo.png", b64(logo), "image/png"]]])
    page.wait_for_selector(".item >> nth=1")
    # 1.4.0: NO se mejora sola; espera a que se presione ✨ Mejorar (así se pueden cambiar los ajustes antes)
    page.wait_for_timeout(1200)
    assert page.inner_text(".item.sel .st") == "Por mejorar"
    assert page.is_hidden("#veil") and "✨ Mejorar" in page.inner_text("#msg")
    assert "primary" in page.get_attribute("#enhanceBtn", "class") and page.is_disabled("#saveBtn")
    page.screenshot(path=str(SHOTS / "2a-lista.png"))
    page.click("#enhanceBtn")
    # primero se ve el avance…
    page.wait_for_selector("#veil:not([hidden])")
    page.wait_for_timeout(500)
    page.screenshot(path=str(SHOTS / "2-mejorando.png"))
    # …y luego el antes y después
    page.wait_for_selector("#tagAfter:not([hidden])", timeout=15000)
    assert page.inner_text(".item.sel .st") == "✓ Mejorada"
    assert page.locator("#kindSeg button.on").inner_text() == "🙂 Persona"  # el detector de prueba siempre ve una cara
    assert page.locator("#kindSeg button:visible").count() == 4
    assert "caras rehechas: 1" in page.inner_text("#msg")
    assert "primary" in page.get_attribute("#saveBtn", "class") and "primary" not in page.get_attribute("#enhanceBtn", "class")
    assert page.inner_text(".item >> nth=1 >> .st") == "Por mejorar"  # la otra sigue esperando
    page.click("#enhanceAll")
    page.wait_for_function("document.querySelectorAll('.item .st.ok').length === 2", timeout=15000)
    page.screenshot(path=str(SHOTS / "3-antes-despues.png"))

    # Los botones de abajo no cambian de tamaño ni de lugar al operar
    boxes = lambda: [page.locator(s).bounding_box() for s in ("#moreBtn", "#openBtn", "#saveBtn", "#enhanceBtn", "#kindSeg", "#strengthBox")]  # noqa: E731
    before = boxes()
    page.mouse.move(600, 300)
    page.mouse.down()
    page.mouse.move(900, 300, steps=5)
    page.mouse.up()
    page.mouse.wheel(0, -300)
    page.click("#saveBtn")
    page.wait_for_selector("#askBox:not([hidden])")  # primera vez: avisa dónde quedó (diálogo propio)
    assert "EC-PhotoFix" in page.inner_text("#askBody")
    page.screenshot(path=str(SHOTS / "4-guardada.png"))
    page.click("#askYes")
    page.wait_for_selector(".item.sel .st:has-text('✓ Guardada')")
    after = boxes()
    assert after == before
    saved = Path(app["HOME"]) / "Pictures" / "EC-PhotoFix" / "playa-mejorada.png"
    assert saved.is_file()

    # Intensidad: se mueve la barrita, se ve al instante y queda guardada en la imagen
    assert page.input_value("#strength") == "85"
    page.fill("#strength", "40")
    page.dispatch_event("#strength", "input")
    assert page.inner_text("#strengthVal") == "40 %"
    page.wait_for_timeout(800)
    assert page.input_value("#strength") == "40"
    assert boxes() == before

    # 🧹 Fondo: quitar y ver al instante sobre cuadritos; luego color
    page.click("#bgBtn")
    assert page.is_visible("#bgPanel") and page.is_hidden("#more")
    assert "off" in page.get_attribute("#bgOpts", "class")
    page.click("#bgMode [data-mode='remove']")
    page.wait_for_function("document.querySelector('#bgHelp').textContent.includes('✓')", timeout=15000)
    page.click("#bgFill [data-fill='color']")
    assert "off" not in page.get_attribute("#bgColor", "class")
    page.wait_for_timeout(600)
    panel = page.locator("#bgPanel").bounding_box()
    for sel in ("#bgColor", "#bgTolVal", "#bgFill", "#bgMethod"):  # todo dentro del panel
        b = page.locator(sel).bounding_box()
        assert b["x"] + b["width"] <= panel["x"] + panel["width"] - 8, sel
    page.screenshot(path=str(SHOTS / "4b-fondo.png"))
    page.click("#bgMode [data-mode='keep']")
    page.click("header")
    assert boxes() == before

    # Logo: reconocido como dibujo
    page.click(".item >> nth=1")
    page.click("#bgBtn")
    page.click("#bgMode [data-mode='remove']")
    page.click("#bgFill [data-fill='color']")
    page.wait_for_function("document.querySelector('#bgHelp').textContent.includes('✓')", timeout=15000)
    page.wait_for_timeout(800)
    page.screenshot(path=str(SHOTS / "4c-fondo-logo.png"))
    # del lado «Después», donde no hay figura, se ve el color nuevo (rosa #ff8fc8)
    px = page.evaluate("""() => { const c = document.querySelector('#cv'), r = c.getBoundingClientRect(), k = c.width / r.width;
        // la imagen es cuadrada y va centrada: un punto cerca de su esquina de arriba a la derecha (sin figura)
        const side = Math.min(r.width, r.height) - 32, x = (r.width + side) / 2 - 12, y = (r.height - side) / 2 + 12;
        const d = c.getContext('2d').getImageData(Math.round(x * k), Math.round(y * k), 1, 1).data; return [d[0], d[1], d[2], d[3]]; }""")
    assert abs(px[0] - 255) < 6 and abs(px[1] - 143) < 6 and abs(px[2] - 200) < 6, px
    page.click("#bgMode [data-mode='keep']")
    page.click("header")
    assert page.locator("#kindSeg button.on").inner_text() == "🎨 Dibujo"
    # Más control
    page.click("#moreBtn")
    assert page.is_visible("#more")
    assert "1024×1024" in page.inner_text("#scaleHelp")
    page.click("#scaleSeg [data-scale='2']")
    page.wait_for_function("document.querySelector('#scaleHelp').textContent.includes('512×512')")
    # Usar: Automático / Tarjeta / Procesador
    assert page.locator("#devSeg button.on").inner_text() == "Automático"
    page.click("#devSeg [data-dev='cpu']")
    page.wait_for_function("document.querySelector('#devHelp').textContent.startsWith('Procesador')")
    box = page.locator("#devSeg").bounding_box()
    panel = page.locator("#more").bounding_box()
    assert box["x"] + box["width"] <= panel["x"] + panel["width"]  # cabe en el panel
    page.screenshot(path=str(SHOTS / "5-mas-control.png"))
    page.click("#devSeg [data-dev='auto']")
    page.wait_for_function("document.querySelector('#devHelp').textContent.startsWith('Automático')")
    page.click("header")  # cerrar el panel
    page.wait_for_timeout(800)
    assert page.inner_text(".item.sel .st") == "Por mejorar"  # cambió la escala: espera ✨ Mejorar
    page.click("#enhanceBtn")
    page.wait_for_selector(".item.sel .st.ok", timeout=15000)

    # Quitar: diálogo propio que dice qué se borra y qué no
    page.click(".item.sel .x")
    page.wait_for_selector("#askBox:not([hidden])")
    body = page.inner_text("#askBody")
    assert "NO se borra" in body and "no la has guardado" in body
    page.screenshot(path=str(SHOTS / "6-quitar.png"))
    page.click("#askNo")
    assert page.locator(".item").count() == 2
    page.click(".item.sel .x")
    page.click("#askYes")
    page.wait_for_function("document.querySelectorAll('.item').length === 1")
    assert saved.is_file()


def _lang(page, code):
    page.click("#langBtn")
    with page.expect_navigation():
        page.click(f"#langMenu [data-lang='{code}']")
    page.wait_for_load_state("load")


def test_idioma(page):
    _lang(page, "en")
    assert page.inner_text("#pickMore") == "➕ Add images"
    assert page.inner_text("#tagBefore") == "Before"
    page.screenshot(path=str(SHOTS / "7-ingles.png"))
    _lang(page, "zh")
    assert page.inner_text("#saveBtn") == "💾 保存"
    page.screenshot(path=str(SHOTS / "8-chino.png"))
    _lang(page, "pt")
    assert page.inner_text("#saveBtn") == "💾 Salvar"
    _lang(page, "es")
    assert page.inner_text("#saveBtn") == "💾 Guardar"


def test_ventana_angosta(page):
    """1.0.1: en una ventana de ~1035 px el título se partía y «Guardar» quedaba cortado."""
    for width in (1000, 1035, 1280):
        page.set_viewport_size({"width": width, "height": 720})
        page.evaluate("document.querySelector('#stage').hidden = false; document.querySelector('#empty').hidden = true")
        brand = page.locator(".brand span").bounding_box()
        assert brand["height"] < 30, f"el título se parte en {width}px"
        for sel in ("#saveBtn", "#enhanceBtn", "#openBtn", "#moreBtn", "#bgBtn", "#langBtn", "#strengthBox", "#kindSeg"):
            box = page.locator(sel).bounding_box()
            assert box["x"] >= 0 and box["x"] + box["width"] <= width, f"{sel} no cabe en {width}px"
        for b in page.locator("#kindSeg button:visible").all():  # ningún tipo se parte en dos renglones
            assert b.bounding_box()["height"] < 44, f"un tipo se parte en {width}px"


def test_retoque_a_mano(page, tmp_path):
    """1.7.0: 🩹 Corrector y 🎯 Clonador sobre la imagen ya mejorada; ↶ Deshacer; diálogos propios."""
    from test_retouch import spotted

    spotted().save(tmp_path / "motita.png")
    n = page.locator(".item").count()
    page.evaluate(DROP_JS, [[["motita.png", b64(tmp_path / "motita.png"), "image/png"]]])
    page.wait_for_function(f"document.querySelectorAll('.item').length === {n + 1}")
    page.locator(".item", has_text="motita").click()
    assert page.is_disabled("#retouchBtn")             # antes de mejorar no se puede
    page.click("#enhanceBtn")
    page.wait_for_selector(".item.sel .st.ok", timeout=15000)
    assert page.is_enabled("#retouchBtn")
    page.click("#retouchBtn")
    page.wait_for_selector("#rbar:not([hidden])")
    assert page.is_hidden("#tagBefore")                # en modo retoque se ve solo la mejorada
    box = page.locator("#cv").bounding_box()
    # dónde quedó la motita en pantalla: (100, 100) de 400×300
    x, y = page.evaluate("window.__ecpfToScreen(0.25, 1/3)")
    assert box["x"] < x < box["x"] + box["width"]
    v = page.evaluate("fetch('/api/state').then(r => r.json()).then(s => s.images.find(i => i.name.includes('motita')).version)")
    page.mouse.move(x, y)
    page.screenshot(path=str(SHOTS / "11-retoque-pincel.png"))
    page.mouse.down()
    page.mouse.move(x + 8, y, steps=4)
    page.mouse.up()
    page.wait_for_function(
        f"fetch('/api/state').then(r => r.json()).then(s => s.images.find(i => i.name.includes('motita')).version > {v})", timeout=15000)
    page.wait_for_function("!document.querySelector('#rundo').disabled", timeout=15000)
    # 🎯 Clonador sin origen: avisa que primero Alt+clic
    page.click("#rtool [data-tool='clone']")
    assert "Alt" in page.inner_text("#rhint")
    page.keyboard.down("Alt")
    page.mouse.click(x - 60, y)
    page.keyboard.up("Alt")
    page.mouse.move(x + 40, y + 20)
    page.screenshot(path=str(SHOTS / "12-clonador.png"))
    page.click("#rundo")
    page.wait_for_function("document.querySelector('#rundo').disabled", timeout=15000)
    # salir y volver a mejorar pide confirmación con diálogo propio (hay retoques)
    page.click("#rtool [data-tool='heal']")
    page.mouse.move(x, y); page.mouse.down(); page.mouse.move(x + 5, y, steps=2); page.mouse.up()
    page.wait_for_function("!document.querySelector('#rundo').disabled", timeout=15000)
    page.click("#rdone")
    page.wait_for_selector("#rbar", state="hidden")
    page.click("#enhanceBtn")
    page.wait_for_selector("#askBox:not([hidden])")
    page.screenshot(path=str(SHOTS / "13-aviso-retoques.png"))
    page.click("#askNo")          # «Cancelar»: no se pierde nada
    page.wait_for_selector("#askBox", state="hidden")
    assert page.inner_text(".item.sel .st") == "✓ Mejorada"


def test_tarjeta_preferente_y_restablecer(page, tmp_path):
    """3.8.1: en ⚙ Más control, la casilla de la tarjeta (apagada) y «↺ Restablecer ajustes» con diálogo propio."""
    photo = make_photo(tmp_path / "x.jpg", (200, 150))
    n = page.locator(".item").count()
    page.evaluate(DROP_JS, [[["x.jpg", b64(photo), "image/jpeg"]]])
    page.wait_for_function(f"document.querySelectorAll('.item').length === {n + 1}")
    page.click("#moreBtn")
    assert not page.is_checked("#gpuPref") and "dedicada" in page.inner_text("#gpuHelp")
    page.check("#gpuPref")
    page.wait_for_function("fetch('/api/state').then(r => r.json()).then(s => s.cfg.prefer_gpu === true)")
    page.click("#fmtSeg [data-fmt='webp']")
    page.click("#devSeg [data-dev='cpu']")
    page.wait_for_selector("#gpuPref:disabled")          # con «Procesador» no aplica
    assert not page.is_checked("#gpuPref")
    page.click("#devSeg [data-dev='gpu']")
    page.wait_for_selector("#gpuPref:checked")            # se acordaba
    page.screenshot(path=str(SHOTS / "14-mas-control-tarjeta.png"))
    page.click("#resetCfg")
    page.wait_for_selector("#askBox:not([hidden])")
    assert "NO cambian" in page.inner_text("#askBody") and page.inner_text("#askYes") == "↺ Restablecer"
    page.screenshot(path=str(SHOTS / "15-restablecer.png"))
    page.click("#askNo")                                  # Cancelar: nada cambia
    assert page.is_checked("#gpuPref")
    page.click("#resetCfg")
    page.click("#askYes")
    page.wait_for_function("!document.querySelector('#gpuPref').checked")
    assert page.locator("#fmtSeg button.on").inner_text() == "PNG"
    assert page.locator("#devSeg button.on").inner_text() == "Automático"
