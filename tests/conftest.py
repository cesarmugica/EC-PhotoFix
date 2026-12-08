"""Prepara un entorno de prueba: Real-ESRGAN de mentira, modelos vacíos y una carpeta de datos temporal."""
import os
import stat
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "src"


def _fake_env(tmp: Path) -> None:
    models = tmp / "models"
    models.mkdir(parents=True, exist_ok=True)
    for name in ("realesrgan-x4plus", "realesrgan-x4plus-anime", "realesr-animevideov3-x2"):
        (models / f"{name}.param").write_text("fake")
        (models / f"{name}.bin").write_bytes(b"0")
    fake = HERE / "fake_realesrgan.py"
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    os.environ["ECPF_REALESRGAN"] = str(fake)
    os.environ["ECPF_MODELS"] = str(models)
    os.environ["ECPF_HOME"] = str(tmp / "home")
    os.environ["FAKE_LOG"] = str(tmp / "fake.log")
    os.environ["ECPF_CPU_MODELS"] = str(_fake_cpu_models(tmp / "models-cpu"))
    os.environ["ECPF_BG_MODEL"] = str(make_fake_bg_model(tmp / "isnet-falso.onnx"))
    os.environ["ECPF_OLD_MODELS"] = str(make_fake_old_models(tmp / "models-vieja"))


def make_fake_old_models(folder: Path) -> Path:
    """«Foto vieja» sustituta: el detector marca como rayón lo muy blanco (> 0.8 en −1…1); LaMa rellena con gris 128."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    folder.mkdir(parents=True, exist_ok=True)
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 1, "h", "w"])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1, "h", "w"])
    thr = numpy_helper.from_array(np.array(0.8, np.float32), "thr")
    nodes = [helper.make_node("Greater", ["input", "thr"], ["g"]), helper.make_node("Cast", ["g"], ["output"], to=TensorProto.FLOAT)]
    g = helper.make_graph(nodes, "detector_falso", [x], [y], initializer=[thr])
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), str(folder / "scratch-detector-fp16.onnx"))
    im = helper.make_tensor_value_info("image", TensorProto.FLOAT, ["batch", 3, 512, 512])
    mk = helper.make_tensor_value_info("mask", TensorProto.FLOAT, ["batch", 1, 512, 512])
    out = helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch", 3, 512, 512])
    nodes = [helper.make_node("Shape", ["image"], ["shp"]),
             helper.make_node("ConstantOfShape", ["shp"], ["output"], value=numpy_helper.from_array(np.array([128.0], np.float32), "v"))]
    g = helper.make_graph(nodes, "lama_falso", [im, mk], [out])
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), str(folder / "lama-512.onnx"))
    return folder


def make_fake_bg_model(path: Path) -> Path:
    """«ISNet» sustituto: la figura es lo rojo (devuelve el canal rojo como máscara, 1×1×1024×1024)."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    x = helper.make_tensor_value_info("input.1", TensorProto.FLOAT, [1, 3, 1024, 1024])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 1, 1024, 1024])
    inits = [numpy_helper.from_array(np.array(v, np.int64), n) for n, v in
             (("starts", [0]), ("ends", [1]), ("axes", [1]))]
    node = helper.make_node("Slice", ["input.1", "starts", "ends", "axes"], ["output"])
    g = helper.make_graph([node], "isnet_falso", [x], [y], initializer=inits)
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), str(path))
    return path


def _fake_cpu_models(folder: Path) -> Path:
    """Los Real-ESRGAN compactos sustitutos para el respaldo con el procesador: agrandan x4 (vecino más cercano)."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    folder.mkdir(parents=True, exist_ok=True)
    for name in ("realesr-general-x4v3.onnx", "realesr-animevideov3.onnx"):
        x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, "h", "w"])
        y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, "h4", "w4"])
        scales = numpy_helper.from_array(np.array([1, 1, 4, 4], np.float32), "scales")
        node = helper.make_node("Resize", ["input", "", "scales"], ["output"], mode="nearest")
        g = helper.make_graph([node], "x4", [x], [y], initializer=[scales])
        onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), str(folder / name))
    return folder


_SESSION_TMP = Path(os.environ.get("ECPF_TEST_TMP", "/tmp/ecpf-tests"))
_fake_env(_SESSION_TMP)
sys.path.insert(0, str(SRC))


@pytest.fixture
def fake_log() -> Path:
    log = Path(os.environ["FAKE_LOG"])
    log.write_text("")
    return log


def make_fake_face_models(folder: Path) -> Path:
    """Modelos de caras sustitutos (ONNX chiquitos):
    - «GFPGAN» que regresa la cara tal cual (así se prueba que enderezar y pegar regresa cada cosa a su lugar);
    - «detector» que siempre encuentra una cara con los ojos bien separados.
    """
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    folder.mkdir(parents=True, exist_ok=True)
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 512, 512])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 3, 512, 512])
    g = helper.make_graph([helper.make_node("Identity", ["input"], ["output"])], "gfpgan_falso", [x], [y])
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), str(folder / "gfpgan-1.4-fp16.onnx"))
    xin = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, "h", "w"])
    consts = {
        "loc": np.zeros((1, 1, 4), np.float32),
        "conf": np.array([[[0.0, 1.0]]], np.float32),
        # 5 puntos alrededor del primer «ancla» (esquina de arriba a la izquierda), separados para que cuente como cara
        "landm": np.array([[[200, 300, 420, 300, 310, 420, 220, 520, 400, 520]]], np.float32),
    }
    nodes = [helper.make_node("Constant", [], [k], value=numpy_helper.from_array(v, k + "_v")) for k, v in consts.items()]
    outs = [helper.make_tensor_value_info(k, TensorProto.FLOAT, list(v.shape)) for k, v in consts.items()]
    g = helper.make_graph(nodes, "detector_falso", [xin], outs)
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), str(folder / "retinaface-mobile0.25.onnx"))
    return folder
