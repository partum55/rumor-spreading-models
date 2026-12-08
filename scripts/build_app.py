"""Copy the Python package into app/py/ so the browser can load it into Pyodide.

Only the modules the web bridge needs are copied (numpy, scipy, networkx only):
visualization/ and experiments.py pull in matplotlib and pandas.
"""

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src" / "rumor_spreading_models"
DEST = ROOT / "app" / "py"
PACKAGE = DEST / "rumor_spreading_models"
SUBPACKAGES = ["models", "simulation", "analysis"]


def copy_package() -> list[str]:
    """Copy the files and return their paths relative to app/py/."""
    shutil.rmtree(DEST, ignore_errors=True)
    PACKAGE.mkdir(parents=True)
    shutil.copy(SRC / "__init__.py", PACKAGE)
    shutil.copy(SRC / "web.py", PACKAGE)
    for name in SUBPACKAGES:
        shutil.copytree(
            SRC / name, PACKAGE / name, ignore=shutil.ignore_patterns("__pycache__")
        )
    return sorted(str(path.relative_to(DEST)) for path in PACKAGE.rglob("*.py"))


def main() -> None:
    files = copy_package()
    (DEST / "files.json").write_text(json.dumps(files, indent=2))
    print(f"copied {len(files)} files to {DEST}")


if __name__ == "__main__":
    main()
