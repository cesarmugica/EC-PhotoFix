"""1.2.0 caras: enderezar, rehacer (GFPGAN) y pegar de vuelta en la imagen agrandada."""

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("onnxruntime")
pytest.importorskip("onnx")

import ecphotofix_faces as F  # noqa: E402
from conftest import make_fake_face_models  # noqa: E402
from test_engine import make_photo  # noqa: E402


def test_semejanza_exacta():
    rng = np.random.default_rng(1)
    src = rng.random((5, 2)) * 100
    ang, k, t = 0.4, 2.5, np.array([30.0, -12.0])
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    dst = (k * rot @ src.T).T + t
    m = F.similarity(src, dst)
    assert np.allclose(m[:, :2], k * rot, atol=1e-6) and np.allclose(m[:, 2], t, atol=1e-6)
    assert np.allclose(F.invert(m) @ np.vstack([dst.T, np.ones(5)]), src.T, atol=1e-6)


def test_anclas_como_facexlib():
    pr = F.priors(64, 96)
    # (64/8)*(96/8)*2 + (64/16)*(96/16)*2 + (64/32)*(96/32)*2
    assert len(pr) == 8 * 12 * 2 + 4 * 6 * 2 + 2 * 3 * 2
    assert np.allclose(pr[0], [4 / 96, 4 / 64, 16 / 96, 16 / 64])


def test_pegar_regresa_la_cara_a_su_lugar(tmp_path):
    """Con un GFPGAN que no cambia nada, la imagen agrandada debe quedar casi igual (y fuera de la cara, idéntica)."""
    models = make_fake_face_models(tmp_path / "m")
    fr = F.FaceRestorer(models / "gfpgan-1.4-fp16.onnx", models / "retinaface-mobile0.25.onnx", lambda m: None)
    original = Image.open(make_photo(tmp_path / "f.png", (600, 500))).convert("RGB")
    points = np.array([[290, 230], [320, 230], [305, 245], [293, 262], [317, 262]], float)  # cara chiquita en medio
    fr.detect = lambda img, threshold=0.8: [{"box": [270, 200, 340, 290], "score": 1.0, "points": points}]
    fr._load()
    up = original.resize((1200, 1000), Image.Resampling.LANCZOS)
    before = np.asarray(up, dtype=np.int16).copy()
    assert fr.enhance(original, up) == 1
    after = np.asarray(up, dtype=np.int16)
    face = (slice(230 * 2, 265 * 2), slice(290 * 2, 320 * 2))
    assert np.abs(after[face] - before[face]).mean() < 12  # misma imagen (solo cambia por volver a muestrear)
    assert (after[:300, :300] == before[:300, :300]).all() and (after[-300:, -300:] == before[-300:, -300:]).all()
    assert np.abs(after - before).max() > 0  # sí se pegó algo


def test_detector_encuentra_y_descarta_caras_chiquitas(tmp_path):
    models = make_fake_face_models(tmp_path / "m")
    fr = F.FaceRestorer(models / "gfpgan-1.4-fp16.onnx", models / "retinaface-mobile0.25.onnx", lambda m: None)
    faces = fr.detect(Image.new("RGB", (640, 480), "gray"))
    assert len(faces) == 1 and faces[0]["points"].shape == (5, 2)
    eye = np.linalg.norm(faces[0]["points"][0] - faces[0]["points"][1])
    assert eye >= F.MIN_EYE_DIST


def test_buscar_modelos(tmp_path, monkeypatch):
    monkeypatch.delenv("ECPF_FACE_MODELS", raising=False)
    assert F.find_models(tmp_path) is None
    make_fake_face_models(tmp_path / "m")
    gfp, det = F.find_models(tmp_path / "nada", tmp_path / "m")
    assert gfp.name == "gfpgan-1.4-fp16.onnx" and det.name == "retinaface-mobile0.25.onnx"


def test_persona_en_el_servidor_y_cambiar_sin_repetir_real_esrgan(tmp_path, fake_log):
    """Foto con cara → «Persona» sola; cambiar entre Persona y Foto reutiliza lo de Real-ESRGAN."""
    import os
    import subprocess
    import sys
    import time

    import test_server as T

    port = 8899
    env = dict(os.environ, ECPF_HOME=str(tmp_path / "home"), HOME=str(tmp_path / "user"),
               ECPF_FACE_MODELS=str(make_fake_face_models(tmp_path / "m")))
    p = subprocess.Popen([sys.executable, str(T.SRC / "ecphotofix_server.py"), "--no-browser", "--stay", "--port", str(port)], env=env)
    old = T.PORT
    T.PORT = port
    try:
        for _ in range(50):
            try:
                if T.call("/api/ping")[0] == 200:
                    break
            except OSError:
                time.sleep(0.1)
        assert T.call("/api/state")[1]["faces_model"] is True
        r = T.upload(make_photo(tmp_path / "gente.jpg", (300, 240)))[1]
        im = T.im_state(r["id"])
        assert im["kind"] == "person" and im["faces_found"] == 1 and im["strength"] == 85
        T.call("/api/enhance", {"ids": [r["id"]]})
        im = T.wait_done(r["id"])
        assert im["status"] == "done" and im["faces"] == 1
        runs = len(fake_log.read_text().splitlines())
        for kind, faces in (("photo", 0), ("person", 1)):
            T.call("/api/set", {"id": r["id"], "kind": kind})
            T.call("/api/enhance", {"ids": [r["id"]]})
            im = T.wait_done(r["id"])
            assert im["status"] == "done" and im["kind"] == kind and im["faces"] == faces
        assert len(fake_log.read_text().splitlines()) == runs  # Real-ESRGAN no se volvió a correr
        T.call("/api/set", {"id": r["id"], "scale": 2})  # cambiar la escala sí necesita Real-ESRGAN otra vez
        T.call("/api/enhance", {"ids": [r["id"]]})
        T.wait_done(r["id"])
        assert len(fake_log.read_text().splitlines()) == runs + 1
    finally:
        T.PORT = old
        p.terminate()
        p.wait(5)


def _negative_gfpgan(path):
    """Un «GFPGAN» que entrega el negativo de la cara (lo que hizo la Intel HD 520 de César con DirectML)."""
    import onnx
    from onnx import TensorProto, helper

    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 512, 512])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 512, 512])
    g = helper.make_graph([helper.make_node("Neg", ["input"], ["output"])], "gfpgan_negativo", [x], [y])
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), str(path))
    return path


def _face_setup(tmp_path, gfpgan):
    models = make_fake_face_models(tmp_path / "m")
    calls = []
    fr = F.FaceRestorer(gfpgan or models / "gfpgan-1.4-fp16.onnx", models / "retinaface-mobile0.25.onnx", lambda m: None,
                        on_cpu_fallback=lambda: calls.append(1))
    original = Image.open(make_photo(tmp_path / "f.png", (600, 500))).convert("RGB")
    points = np.array([[290, 230], [320, 230], [305, 245], [293, 262], [317, 262]], float)
    fr.detect = lambda img, threshold=0.8: [{"box": [270, 200, 340, 290], "score": 1.0, "points": points}]
    return fr, original, models, calls


def test_cara_en_negativo_no_se_pega(tmp_path):
    """1.2.2: si la cara rehecha no se parece a la original (negativo, basura), se deja la foto como estaba."""
    fr, original, _m, _c = _face_setup(tmp_path, _negative_gfpgan(tmp_path / "neg.onnx"))
    up = original.resize((1200, 1000), Image.Resampling.LANCZOS)
    before = np.asarray(up).copy()
    assert fr.enhance(original, up) == 0
    assert (np.asarray(up) == before).all()


def test_tarjeta_que_rehace_mal_pasa_al_procesador_y_se_recuerda(tmp_path):
    fr, original, models, calls = _face_setup(tmp_path, None)
    fr._load()
    import onnxruntime as ort

    fr._gfp = ort.InferenceSession(str(_negative_gfpgan(tmp_path / "neg.onnx")), providers=["CPUExecutionProvider"])
    fr.device = "gpu"  # como si la sesión mala fuera la de la tarjeta
    up = original.resize((1200, 1000), Image.Resampling.LANCZOS)
    assert fr.enhance(original, up) == 1          # se rehizo con el «procesador» (el GFPGAN bueno)
    assert fr.cpu_only and fr.device == "cpu" and calls == [1]


def test_parecido_con_caras_reales_de_referencia():
    """Los límites salen de medir GFPGAN real: buenas r≥0.97; negativo r≈−1; basura r≈0."""
    rng = np.random.default_rng(3)
    base = Image.fromarray((rng.random((64, 64, 3)) * 255).astype(np.uint8)).resize((512, 512), Image.Resampling.BICUBIC)
    from PIL import ImageFilter, ImageOps

    assert F.FaceRestorer.looks_right(base, base.filter(ImageFilter.UnsharpMask(4, 150)))
    assert not F.FaceRestorer.looks_right(base, ImageOps.invert(base))
    assert not F.FaceRestorer.looks_right(base, Image.new("RGB", (512, 512), (0, 0, 0)))
