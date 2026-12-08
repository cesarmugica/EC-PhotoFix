"""3.8.1: «Usar preferentemente la tarjeta de video» — prueba tarjeta vs procesador y regreso al procesador."""
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest

import ecphotofix_gpu as G
import ecphotofix_oldphoto as O


def test_agree():
    a = [np.linspace(0, 1, 1000).reshape(10, 100)]
    assert G.agree(a, [a[0] + 0.001])                 # fp16: diferencia chiquita → igual
    assert not G.agree(a, [1 - a[0]])                 # «negativo»
    assert not G.agree(a, [np.full_like(a[0], np.nan)])
    assert not G.agree(a, [np.random.default_rng(0).random(a[0].shape)])  # basura
    assert not G.agree(a, [])


class FakeGPU:
    """Se hace pasar por una sesión de DirectML: igual que el procesador, o «inventando» (como la Intel HD 520)."""
    def __init__(self, real, broken):
        self.real, self.broken = real, broken

    def get_inputs(self):
        return self.real.get_inputs()

    def run(self, names, feed):
        out = self.real.run(names, feed)
        return [1 - o for o in out] if self.broken else out


@pytest.fixture
def fake_dml(monkeypatch):
    state = {"broken": False, "fail": False}
    real_session = ort.InferenceSession

    def session(path, opts=None, providers=None):
        cpu = real_session(path, opts, providers=["CPUExecutionProvider"])
        if providers and providers[0] == G.DML:
            if state["fail"]:
                raise RuntimeError("DirectML no arrancó")
            return FakeGPU(cpu, state["broken"])
        return cpu

    monkeypatch.setattr(ort, "get_available_providers", lambda: [G.DML, G.CPU])
    monkeypatch.setattr(ort, "InferenceSession", session)
    return state


def lama_path():
    return O.find_models(Path(os.environ["ECPF_OLD_MODELS"]))[1]


def test_apagado_va_en_el_procesador(fake_dml):
    sess, dev = G.session(lama_path(), False, O._probe_lama, print, "LaMa")
    assert dev == "cpu" and not isinstance(sess, FakeGPU)


def test_tarjeta_buena_se_usa(fake_dml):
    logs = []
    sess, dev = G.session(lama_path(), True, O._probe_lama, logs.append, "LaMa")
    assert dev == "gpu" and isinstance(sess, FakeGPU) and "tarjeta de video" in logs[-1]


def test_tarjeta_que_inventa_se_queda_en_procesador(fake_dml):
    fake_dml["broken"] = True
    logs = []
    sess, dev = G.session(lama_path(), True, O._probe_lama, logs.append, "LaMa")
    assert dev == "cpu" and "distintos" in logs[-1]


def test_tarjeta_que_falla_se_queda_en_procesador(fake_dml):
    fake_dml["fail"] = True
    assert G.session(lama_path(), True, O._probe_lama, print, "LaMa")[1] == "cpu"


def test_sin_directml(monkeypatch):
    monkeypatch.setattr(ort, "get_available_providers", lambda: [G.CPU])
    assert G.session(lama_path(), True, O._probe_lama, print, "LaMa")[1] == "cpu"


def test_fotos_viejas_y_fondo_cambian_de_lugar(fake_dml):
    from PIL import Image

    import ecphotofix_background as B

    det, lama = O.find_models(Path(os.environ["ECPF_OLD_MODELS"]))
    r = O.OldPhotoRestorer(det, lama, print)
    img = Image.new("RGB", (300, 300), (200, 180, 160))
    r.detect(img)
    assert not isinstance(r._det, FakeGPU)          # lo normal: procesador
    r.set_gpu(True)
    assert r._det is None                           # se vuelve a cargar
    r.detect(img)
    m = Image.new("L", (300, 300), 0); m.paste(255, (100, 100, 120, 120))
    r.inpaint(img, m)
    assert isinstance(r._det, FakeGPU) and isinstance(r._lama, FakeGPU)
    ai = B.AIRemover(Path(os.environ["ECPF_BG_MODEL"]), print, gpu=True)
    ai.mask(img)
    assert ai.device == "gpu"
    ai.set_gpu(False); ai.mask(img)
    assert ai.device == "cpu"
