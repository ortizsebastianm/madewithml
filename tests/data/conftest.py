from pathlib import Path

import great_expectations as ge
import pandas as pd
import pytest

DEFAULT_DATASET_LOC = Path(__file__).resolve().parents[2] / "datasets" / "dataset.csv"


def pytest_addoption(parser):
    """Add option to specify dataset location when executing tests from CLI.
    Ex: pytest --dataset-loc=$DATASET_LOC tests/data --verbose --disable-warnings
    """
    parser.addoption("--dataset-loc", action="store", default=None, help="Dataset location.")


@pytest.fixture(scope="module")
def df(request):
    dataset_loc = request.config.getoption("--dataset-loc") or DEFAULT_DATASET_LOC
    df = ge.dataset.PandasDataset(pd.read_csv(dataset_loc))
    return df
