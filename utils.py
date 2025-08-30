from __future__ import annotations
import csv
import os
from datetime import datetime
from pathlib import Path


ISO = "%Y-%m-%dT%H-%M-%S"


def ts() -> str:
    return datetime.now().strftime(ISO)




def ensure_dir(p: str | os.PathLike) -> Path:
    path = Path(p)
    path.mkdir(parents=True, exist_ok=True)
    return path




def init_csv(path: str | os.PathLike, header=("timestamp","camera_id","event","person","details")):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(list(header))




def append_event(path: str | os.PathLike, camera_id: str, event: str, person: str|None, details: str=""):
    with Path(path).open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([ts(), camera_id, event, person or "", details])
