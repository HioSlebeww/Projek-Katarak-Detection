from copy import deepcopy

import cv2
import numpy as np
import pytest

from cataract_detection.config import DEFAULTS


@pytest.fixture
def feature_config():
    return deepcopy(DEFAULTS["features"])


@pytest.fixture
def experiment(tmp_path):
    """Tiny synthetic images test plumbing ONLY, not medical performance."""
    rng = np.random.default_rng(42)
    for split in ("train", "valid"):
        for name in ("normal", "cataract"):
            folder = tmp_path / split / name
            folder.mkdir(parents=True)
            for i in range(3):
                image = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
                assert cv2.imwrite(str(folder / f"{i}.png"), image)
    config = deepcopy(DEFAULTS)
    config["data"] = {"train_dir": str(tmp_path / "train"), "valid_dir": str(tmp_path / "valid")}
    config["output_dir"] = str(tmp_path / "artifacts")
    config["model"].update(n_estimators=10, n_jobs=1)
    return config
