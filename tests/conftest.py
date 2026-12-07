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


_SESSION_TMP = Path(os.environ.get("ECPF_TEST_TMP", "/tmp/ecpf-tests"))
_fake_env(_SESSION_TMP)
sys.path.insert(0, str(SRC))


@pytest.fixture
def fake_log() -> Path:
    log = Path(os.environ["FAKE_LOG"])
    log.write_text("")
    return log
