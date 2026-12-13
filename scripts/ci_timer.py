"""pytest plugin recording setup, call and teardown seconds per file."""
from collections import defaultdict
import json
import os
from pathlib import Path

times = defaultdict(float)


def pytest_runtest_logreport(report):
    times[report.nodeid.split("::", 1)[0].replace("\\", "/")] += report.duration


def pytest_sessionfinish(session, exitstatus):
    if exitstatus == 0:
        target = Path(".ci-times") / (os.environ["SLOT"] + ".json")
        target.parent.mkdir(exist_ok=True)
        target.write_text(json.dumps(times, indent=2))
