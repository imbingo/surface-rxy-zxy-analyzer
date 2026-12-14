"""Compatibility entry for source checkouts. The installer ships the implementation."""
import surface_analyzer.generic_fit.alignment as _implementation


def __getattr__(name):
    return getattr(_implementation, name)
