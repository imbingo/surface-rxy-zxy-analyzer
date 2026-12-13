# -*- coding: utf-8 -*-
"""Stable launcher used by source runs and Windows release builds."""

from surface_analyzer.cli import main


if __name__ == "__main__":
    import multiprocessing
    multiprocessing.freeze_support()
    raise SystemExit(main())
