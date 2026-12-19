"""Version metadata kept separate from UI and algorithms."""

import json
import sys
from pathlib import Path


APP_VERSION = "V5.2.0.1"
RELEASE_CHANNEL = "trial"
DISPLAY_VERSION = APP_VERSION + (" 试用版" if RELEASE_CHANNEL == "trial" else "")
SOURCE_BASE_VERSION = "V3.9.3"


def _packaged_identity() -> tuple[str, str]:
    roots = [
        Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1])),
        Path(__file__).resolve().parents[1],
    ]
    for root in roots:
        path = root / "installer" / "generated_build_info.json"
        if not path.exists():
            continue
        try:
            metadata = json.loads(path.read_text(encoding="utf-8"))
            if str(metadata.get('version','')).lstrip('Vv') != APP_VERSION.lstrip('Vv'):
                continue
            value = str(metadata.get("source_commit", "")).strip()
        except (OSError, ValueError, TypeError):
            continue
        if value:
            return value, str(metadata.get("build_number", ""))
    return "development", ""


SOURCE_COMMIT, BUILD_NUMBER = _packaged_identity()

__version__ = APP_VERSION
