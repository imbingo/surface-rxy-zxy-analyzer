"""Check the same downloaded bytes for rehearsals and publication."""
import hashlib
import json
import os
from pathlib import Path


def validate(root, commit, build):
    def read(name):
        return json.loads((root / name).read_text(encoding="utf-8-sig"))

    manifest = read("release/update_manifest.json")
    version = manifest["version"]
    if manifest["source_commit"] != commit or manifest["build_number"] != build:
        raise ValueError("Candidate does not belong to this build")
    for path, checks in [
        (".qa/v519/frozen-smoke.json", ["ok"]),
        (".qa/image-location-smoke.json", ["ok", "no_image_locked", "z_unchanged"]),
        (".qa/installer/installer-qa.json", ["clean_install", "upgrade", "uninstall", "user_data_preserved"]),
    ]:
        report = read(path)
        if (report["source_commit"] != commit or report["version"] != "V" + version
                or any(report[key] is not True for key in checks)):
            raise ValueError(f"Invalid acceptance report {path}")
    installers = list((root / "release").glob("*.exe"))
    main = root / "release" / f"SurfaceRxyZxyAnalyzer_Setup_V{version}.exe"
    if len(installers) != 2 or main not in installers or not any("VigImageExtension" in p.name for p in installers):
        raise ValueError("Expected main and VIG installers")
    for path in installers:
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != path.with_suffix(".exe.sha256").read_text(encoding="utf-8-sig").split()[0].lower():
            raise ValueError(f"Checksum mismatch {path}")
        if path == main and (manifest["artifact"] != path.name or manifest["sha256"] != digest
                             or manifest["size_bytes"] != path.stat().st_size):
            raise ValueError("Manifest does not match installer")
    return version


if __name__ == "__main__":
    print(validate(Path("artifacts"), os.environ["GITHUB_SHA"], os.environ["SURFACE_BUILD_NUMBER"]))
