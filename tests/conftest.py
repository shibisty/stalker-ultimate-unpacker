"""Shared test setup.

Tests that need files of the original game look for them under SUU_REF: a folder with SoC escape's own level,
level.geom and lmap#*.dds (from the game's archives, not a level we built); they are skipped when it is not set.
The small reference values those tests compare against live in tests/ref and are kept in the repository."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
REF = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref")


def game_ref(*names):
    base = os.environ.get("SUU_REF", "")
    paths = [os.path.join(base, n) for n in names]
    if not base or not all(os.path.exists(p) for p in paths):
        pytest.skip("original game files: set SUU_REF")
    return paths if len(paths) > 1 else paths[0]
