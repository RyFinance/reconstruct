import json
from dataclasses import asdict
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

import cv2 as cv
import numpy as np

from .model import Building


def save(path, history, index, source, flat):
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with ZipFile(tmp_path, "w", ZIP_DEFLATED) as z:
            z.writestr(
                "model.json",
                json.dumps(
                    {
                        "version": 1,
                        "index": index,
                        "history": [[name, asdict(m)] for name, m in history],
                    },
                    allow_nan=False,
                ),
            )
            for key, a in [("source", source), ("rectified", flat)]:
                if a is not None:
                    z.writestr(
                        key + ".png", cv.imencode(".png", a[:, :, ::-1])[1].tobytes()
                    )
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)


def load(path):
    with ZipFile(path) as z:
        if sum(f.file_size for f in z.infolist()) > 300_000_000:
            raise ValueError("Project too large")
        data = json.loads(z.read("model.json"))
        if data["version"] != 1:
            raise ValueError("Unknown project format")
        history = [(name, Building.read(m)) for name, m in data["history"]]

        def read(key):
            if key + ".png" in z.namelist():
                return cv.imdecode(np.frombuffer(z.read(key + ".png"), np.uint8), 1)[
                    :, :, ::-1
                ].copy()

        if not 0 <= data["index"] < len(history):
            raise ValueError("Missing revision")
        return history, data["index"], read("source"), read("rectified")
