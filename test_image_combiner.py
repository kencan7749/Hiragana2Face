"""Convenience entry point to run image combiner tests with `python test_image_combiner.py`."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

TEST_FILE = Path(__file__).resolve().parent / "tests" / "test_image_combiner.py"


def main() -> int:
    sys.modules.pop("test_image_combiner", None)
    return pytest.main([str(TEST_FILE)])


if __name__ == "__main__":
    raise SystemExit(main())
