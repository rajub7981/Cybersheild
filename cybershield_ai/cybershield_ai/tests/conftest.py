import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_generator import generate_dataset  # noqa: E402
from src.models import train_detector  # noqa: E402


@pytest.fixture(scope="session")
def small_detector():
    """A small, fast detector shared by all tests."""
    df = generate_dataset(6000, seed=1)
    return train_detector(df, n_estimators=40, data_source="test")
