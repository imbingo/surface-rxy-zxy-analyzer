"""Select affected tests and balance whole files using recent Windows timings."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys

SEED = Path(__file__).with_name("ci_timings.json")
HISTORY = Path(".ci-times")
RULES = {
    "surface_analyzer/theme.py": "theme theme_visibility ui_polish workspace_navigation color_scale_controls",
    "surface_analyzer/image_location_tools.py": "image_location optical_overlay roi_shapes_and_rz edit_history",
    "surface_analyzer/image_recognition.py": "image_location optical_overlay v519_readers_and_workspace",
    "surface_analyzer/optical_overlay.py": "optical_overlay image_location v519_readers_and_workspace xy_display",
    "surface_analyzer/optical_tools.py": "optical_overlay image_location xy_display roi_shapes_and_rz",
    "surface_analyzer/roi_tools.py": "roi_shapes_and_rz roi_color_domains edit_history image_location v518_stability_and_ux",
    "surface_analyzer/vig_automation_dialog.py": "vig_automation_layout vig_keywords vig_automation vig_automation_upgrades",
    "surface_analyzer/adjustment_panel.py": "adjustment adjustment_panel",
    "scripts/sync_downloads.py": "download_table",
    "scripts/preview_image_location.py": "image_location",
    "scripts/preview_v519.py": "v519_readers_and_workspace v519_guided_docking",
}


def select(changes, files):
    if not changes:
        return files, "full"
    chosen = set()
    for path in changes:
        if path == "README.md" or (path.startswith("docs/") and path.endswith(".md")):
            continue
        if path in files:
            chosen.add(path)
        elif path in RULES:
            chosen.update(f"tests/test_{key}.py" for key in RULES[path].split())
        else:
            return files, "full"
    if not chosen <= set(files):
        return files, "full"
    return sorted(chosen), "targeted" if chosen else "docs"


def weights():
    result = json.loads(SEED.read_text())
    for path in HISTORY.glob("*.json"):
        try:
            recent = json.loads(path.read_text())
            if isinstance(recent, dict):
                for name, value in recent.items():
                    if isinstance(value, (int, float)) and 0 < value < 86400 and math.isfinite(value):
                        result[name] = value
        except (ValueError, OSError):
            continue
    return result


def balance(files, times, limit=6):
    def cost(path):
        return max(1, times.get(path, 15))
    count = min(limit, len(files), max(1, math.ceil(sum(map(cost, files)) / 90)))
    bins = [[] for _ in range(count)]
    loads = [0] * count
    for path in sorted(files, key=lambda p: (-cost(p), p)):
        slot = min(range(count), key=loads.__getitem__)
        bins[slot].append(path)
        loads[slot] += cost(path)
    return [dict(slot=i, files=sorted(group), seconds=round(loads[i]))
            for i, group in enumerate(bins)]


def changed(base):
    if not base:
        return []
    diff = subprocess.run(["git", "diff", "--no-renames", "--name-only", "-z", base, "HEAD"],
                          stdout=subprocess.PIPE)
    return [] if diff.returncode or not diff.stdout else os.fsdecode(diff.stdout).rstrip("\0").split("\0")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--run", action="store_true", help="Run selected tests locally")
    parser.add_argument("paths", nargs="*")
    args = parser.parse_args()
    files = sorted(p.as_posix() for p in Path("tests").rglob("test_*.py"))
    if not files:
        raise SystemExit("No tests found; run from repository root")
    paths = args.paths or changed(args.base)
    selected, mode = select([] if args.full else paths, files)
    groups = balance(selected, weights())
    print(mode, len(selected), "files", json.dumps(groups, indent=2), flush=True)
    if os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf8") as out:
            print("mode=" + mode, file=out)
            print("matrix=" + json.dumps({"include": groups}), file=out)
            print("capture=" + str(any("image_location" in p or "optical" in p or
                                       "image_recognition" in p or "theme" in p or
                                       p.endswith(("/app.py", "/preview_v519.py")) for p in paths)).lower(), file=out)
    if args.run and selected:
        raise SystemExit(subprocess.call([sys.executable, "-m", "pytest", "-q", "--timeout=240", *selected]))


if __name__ == "__main__":
    main()
