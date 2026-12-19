# -*- coding: utf-8 -*-
"""Stable launcher used by source runs and Windows release builds."""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", str(min(4, os.cpu_count() or 1)))

from surface_analyzer.cli import main


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    raise SystemExit(main())
