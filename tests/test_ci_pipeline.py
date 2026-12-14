import json
from pathlib import Path

import pytest

from scripts.ci_plan import RULES, balance, select
from scripts.generate_release_metadata import write_build_info, write_manifest
from scripts.verify_candidate import validate


def test_routing_fails_closed_and_balances_once():
    files = sorted(p.as_posix() for p in Path("tests").rglob("test_*.py"))
    for path in RULES:
        subset, mode = select([path], files)
        assert mode == "targeted" and subset and len(subset) < len(files)
    assert select(["docs/notes.md"], files) == ([], "docs")
    for paths in ([], ["tests/test_deleted.py"], ["README.md", "surface_analyzer/app.py"]):
        assert select(paths, files) == (files, "full")
    timing = {files[0]: 500, files[1]: 440}
    groups = balance(files, timing)
    assert sorted(f for group in groups for f in group["files"]) == files
    assert all(not set(files[:2]) <= set(group["files"]) for group in groups)


def test_candidate_integrity_and_identity(tmp_path, monkeypatch):
    from scripts import generate_release_metadata as metadata
    monkeypatch.setattr(metadata, "git_commit", lambda: "abc")
    monkeypatch.setenv("SURFACE_BUILD_NUMBER", "12.456")
    folder = tmp_path / "release"
    folder.mkdir()
    write_build_info(folder / "identity.json", "5.1.9")
    assert json.loads((folder / "identity.json").read_text())["build_number"] == "12.456"
    main = folder / "SurfaceRxyZxyAnalyzer_Setup_V5.1.9.exe"
    other = folder / "SurfaceAnalyzer_VigImageExtension_Setup_V1.5.0.exe"
    for path in [other, main]:
        path.write_bytes(path.name.encode())
        write_manifest(folder / "update_manifest.json", path, "5.1.9")
    for file in ["v519/frozen-smoke.json", "image-location-smoke.json", "installer/installer-qa.json"]:
        report = tmp_path / ".qa" / file
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(dict(source_commit="abc", version="V5.1.9", ok=True,
            clean_install=True, upgrade=True, uninstall=True, user_data_preserved=True,
            no_image_locked=True, z_unchanged=True)))
    assert validate(tmp_path, "abc", "12.456") == "5.1.9"
    with pytest.raises(ValueError):
        validate(tmp_path, "abc", "12.457")
    other.write_bytes(b"modified")
    with pytest.raises(ValueError, match="Checksum"):
        validate(tmp_path, "abc", "12.456")
