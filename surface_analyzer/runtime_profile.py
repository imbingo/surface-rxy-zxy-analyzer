"""Isolated settings and bundled VIG for the laboratory test release."""
import os
import shutil
import sys
from pathlib import Path
from .version import RELEASE_CHANNEL


def activate():
    if RELEASE_CHANNEL not in ("vig-test", "image-association"):
        return None
    from PyQt6.QtCore import QSettings
    root = Path(os.environ.get("SURFACE_ANALYZER_PROFILE_ROOT") or
                Path(os.environ.get("LOCALAPPDATA", Path.home() / ".local" / "share")) /
                ("SurfaceRxyZxyAnalyzerImageAssociation" if RELEASE_CHANNEL == "image-association" else "SurfaceRxyZxyAnalyzerVIGTest"))
    root.mkdir(parents=True, exist_ok=True)
    os.environ["SURFACE_ANALYZER_PROFILE_ROOT"] = str(root)
    QSettings.setDefaultFormat(QSettings.Format.IniFormat)
    QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, str(root / "settings"))
    resources = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))
    source = resources / ("bundled_module_extensions" if getattr(sys, "frozen", False) else "extensions") / "vig-image"
    destination = root / "module_extensions" / "vig-image"
    if source.is_dir():
        destination.mkdir(parents=True, exist_ok=True)
        for file in source.iterdir():
            if file.suffix in (".py", ".json"):
                target = destination / file.name
                if not target.exists() or target.read_bytes() != file.read_bytes():
                    shutil.copy2(file, target)
    return root


def profile_settings(organization, application):
    from PyQt6.QtCore import QSettings
    profile = os.environ.get("SURFACE_ANALYZER_PROFILE_ROOT")
    if profile:
        return QSettings(str(Path(profile) / "settings" / (organization + "-" + application + ".ini")), QSettings.Format.IniFormat)
    return QSettings(organization, application)
