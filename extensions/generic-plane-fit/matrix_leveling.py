"""Compatibility entry for source checkouts. The installer ships the implementation."""
import surface_analyzer.generic_fit.matrix_leveling as _implementation


def __getattr__(name):
    return getattr(_implementation, name)
