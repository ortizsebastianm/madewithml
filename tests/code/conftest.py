from pathlib import Path

import pytest

from madewithml.data import CustomPreprocessor


@pytest.fixture
def dataset_loc():
    return str(Path(__file__).resolve().parents[2] / "datasets" / "dataset.csv")


@pytest.fixture
def preprocessor():
    return CustomPreprocessor()
