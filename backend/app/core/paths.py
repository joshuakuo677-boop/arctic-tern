from __future__ import annotations

import shutil
import sys
from pathlib import Path


BACKEND_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = BACKEND_ROOT.parent
LEGACY_RUNTIME_DATA_ROOT = REPO_ROOT / "runtime_data"
RUNTIME_LIBRARY_NAME = "Cessna Model 172S NAV III"
LEGACY_LIBRARY_NAMES = ("Cessna 172S",)
RUNTIME_DATA_ROOT = LEGACY_RUNTIME_DATA_ROOT / RUNTIME_LIBRARY_NAME
AUTOMERGE_DOC_ID = "__automerge__"
AUTOMERGE_ROOT = RUNTIME_DATA_ROOT / AUTOMERGE_DOC_ID


def ensure_runtime_data_root() -> Path:
    LEGACY_RUNTIME_DATA_ROOT.mkdir(parents=True, exist_ok=True)
    RUNTIME_DATA_ROOT.mkdir(parents=True, exist_ok=True)

    for legacy_name in LEGACY_LIBRARY_NAMES:
        legacy_root = LEGACY_RUNTIME_DATA_ROOT / legacy_name
        if not legacy_root.exists() or not legacy_root.is_dir():
            continue
        for child in legacy_root.iterdir():
            target = RUNTIME_DATA_ROOT / child.name
            if target.exists():
                continue
            shutil.move(str(child), str(target))
        try:
            legacy_root.rmdir()
        except OSError:
            pass

    for child in LEGACY_RUNTIME_DATA_ROOT.iterdir():
        if not child.is_dir():
            continue
        if child.name == RUNTIME_LIBRARY_NAME:
            continue
        if child.name in LEGACY_LIBRARY_NAMES:
            continue
        target = RUNTIME_DATA_ROOT / child.name
        if target.exists():
            continue
        shutil.move(str(child), str(target))

    return RUNTIME_DATA_ROOT


ensure_runtime_data_root()

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
