import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture()
def tmp_settings(tmp_path, monkeypatch):
    """Isola dados, rodadas e fila numa pasta temporária."""
    for key in ("data_dir", "runs_dir", "queue_dir", "weights_dir"):
        monkeypatch.setenv(f"MAPPER42_{key.upper()}", str(tmp_path / key))
    return tmp_path


@pytest.fixture()
def synthetic(tmp_settings):
    from mapper42.data.synthetic import build
    return build("synthetic", n_train=12, n_val=6, size=256, seed=0)
