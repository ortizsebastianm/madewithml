import pytest


def pytest_addoption(parser):
    parser.addoption("--run-id", action="store", default=None, help="Run ID of model to use.")
    parser.addoption(
        "--run-ray",
        action="store_true",
        default=False,
        help="Run tests that initialize Ray.",
    )
    parser.addoption(
        "--run-training",
        action="store_true",
        default=False,
        help="Run distributed training/tuning tests.",
    )


def pytest_ignore_collect(path, config):
    path_str = str(path)
    if not config.getoption("--run-training") and path_str.endswith(("test_train.py", "test_tune.py")):
        return True
    if not config.getoption("--run-id") and "/tests/model" in path_str:
        return True
    return False


def pytest_collection_modifyitems(config, items):
    run_ray = config.getoption("--run-ray") or config.getoption("--run-training")
    run_training = config.getoption("--run-training")
    skip_ray = pytest.mark.skip(reason="needs --run-ray or --run-training")
    skip_training = pytest.mark.skip(reason="needs --run-training")
    for item in items:
        if "ray" in item.keywords and not run_ray:
            item.add_marker(skip_ray)
        if "training" in item.keywords and not run_training:
            item.add_marker(skip_training)
