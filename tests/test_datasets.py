"""Abdullah and Kaan: add preprocessing and metric tests here."""

from __future__ import annotations

import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from tests.test_dataset_diabetes import run_diabetes_tests


def test_diabetes_suite() -> None:
    """Runs Abdullah Kasım's Diabetes preprocessing, objective, and metric tests."""
    run_diabetes_tests()


if __name__ == "__main__":
    run_diabetes_tests()

