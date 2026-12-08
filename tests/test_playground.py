"""The browser playground (app/world.js) follows the rumor rules of the package."""

import shutil
import subprocess
from pathlib import Path

import pytest

WORLD_TEST = Path(__file__).parents[1] / "app" / "world.test.mjs"


def test_playground_rules_match_closed_formula() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    result = subprocess.run(
        [node, str(WORLD_TEST)], capture_output=True, text=True, timeout=180
    )
    assert result.returncode == 0, result.stderr
