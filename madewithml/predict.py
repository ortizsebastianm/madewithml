import atexit
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import ray
import torch
import typer
from numpyencoder import NumpyEncoder
from ray.air import Result
from ray.train.torch.torch_checkpoint import TorchCheckpoint

from madewithml import runtime
from madewithml.config import logger, mlflow
from madewithml.data import CustomPreprocessor
from madewithml.models import FinetunedLLM
from madewithml.utils import pad_array

# Initialize Typer CLI app
app = typer.Typer()


def decode(indices: Iterable[Any], index_to_class: dict) -> list:
    """Decode indices to labels.

    Args:
        indices (Iterable[Any]): Iterable (list, array, etc.) with indices.
        index_to_class (Dict): mapping between indices and labels.

    Returns:
        List: list of labels.
    """
    return [index_to_class[index] for index in indices]


def format_prob(prob: Iterable, index_to_class: dict) -> dict:
    """Format probabilities to a dictionary mapping class label to probability.

    Args:
        prob (Iterable): probabilities.
        index_to_class (Dict): mapping between indices and labels.

    Returns:
        Dict: Dictionary mapping class label to probability.
    """
    d = {}
    for i, item in enumerate(prob):
        d[index_to_class[i]] = item
    return d


class TorchPredictor:
    def __init__(self, preprocessor, model):
        self.preprocessor = preprocessor
        self.model = model
        self.model.eval()

    def collate(self, batch):
        batch = batch.copy()
        batch["ids"] = pad_array(batch["ids"])
        batch["masks"] = pad_array(batch["masks"])
        dtypes = {"ids": torch.int32, "masks": torch.int32, "targets": torch.int64}
        device = next(self.model.parameters()).device
        return {key: torch.as_tensor(array, dtype=dtypes[key], device=device) for key, array in batch.items()}

    def __call__(self, batch):
        results = self.model.predict(self.collate(batch))
        return {"output": results}

    def predict_proba(self, batch):
        results = self.model.predict_proba(self.collate(batch))
        return {"output": results}

    def predict_dataset(self, ds, batch_size=32):
        outputs = []
        for batch in ds.iter_batches(batch_size=batch_size, batch_format="numpy"):
            outputs.append(self.model.predict(self.collate(batch)))
        return np.concatenate(outputs) if outputs else np.array([])

    def predict_proba_dataset(self, ds, batch_size=32):
        outputs = []
        for batch in ds.iter_batches(batch_size=batch_size, batch_format="numpy"):
            outputs.append(self.model.predict_proba(self.collate(batch)))
        return np.concatenate(outputs) if outputs else np.empty((0, self.model.num_classes))

    def get_preprocessor(self):
        return self.preprocessor

    @classmethod
    def from_checkpoint(cls, checkpoint, device=None):
        metadata = checkpoint.get_metadata()
        preprocessor = CustomPreprocessor(class_to_index=metadata["class_to_index"])
        model = FinetunedLLM.load(
            Path(checkpoint.path, "args.json"),
            Path(checkpoint.path, "model.pt"),
            device=device or runtime.INFERENCE_DEVICE,
        )
        return cls(preprocessor=preprocessor, model=model)


def predict_proba(
    ds: ray.data.dataset.Dataset,
    predictor: TorchPredictor,
) -> list:  # pragma: no cover, tested with inference workload
    """Predict tags (with probabilities) for input data from a dataframe.

    Args:
        df (pd.DataFrame): dataframe with input features.
        predictor (TorchPredictor): loaded predictor from a checkpoint.

    Returns:
        List: list of predicted labels.
    """
    preprocessor = predictor.get_preprocessor()
    preprocessed_ds = preprocessor.transform(ds)
    y_prob = predictor.predict_proba_dataset(preprocessed_ds)
    results = []
    for i, prob in enumerate(y_prob):
        tag = preprocessor.index_to_class[prob.argmax()]
        results.append({"prediction": tag, "probabilities": format_prob(prob, preprocessor.index_to_class)})
    return results


@app.command()
def get_best_run_id(
    experiment_name: str = typer.Option("llm", help="experiment to search"),
    metric: str = typer.Option("val_loss", help="metric to order by"),
    mode: str = typer.Option("ASC", help="sort direction (ASC or DESC)"),
) -> str:  # pragma: no cover, mlflow logic
    """Get the best run_id from an MLflow experiment.

    Args:
        experiment_name (str): name of the experiment.
        metric (str): metric to filter by.
        mode (str): direction of metric (ASC/DESC).

    Returns:
        str: best run id from experiment.
    """
    sorted_runs = mlflow.search_runs(
        experiment_names=[experiment_name],
        order_by=[f"metrics.{metric} {mode}"],
    )
    run_id = sorted_runs.iloc[0].run_id
    print(run_id)
    return run_id


def get_best_checkpoint(run_id: str) -> TorchCheckpoint:  # pragma: no cover, mlflow logic
    """Get the best checkpoint from a specific run.

    Args:
        run_id (str): ID of the run to get the best checkpoint from.

    Returns:
        TorchCheckpoint: Best checkpoint from the run.
    """
    artifact_dir = urlparse(mlflow.get_run(run_id).info.artifact_uri).path  # get path from mlflow
    results = Result.from_path(artifact_dir)
    return results.best_checkpoints[0][0]


@app.command()
def predict(
    run_id: str = typer.Option(None, help="id of the specific run to load from"),
    title: str = typer.Option(None, help="project title"),
    description: str = typer.Option(None, help="project description"),
) -> dict:  # pragma: no cover, tested with inference workload
    """Predict the tag for a project given it's title and description.

    Args:
        run_id (str): id of the specific run to load from. Defaults to None.
        title (str, optional): project title. Defaults to "".
        description (str, optional): project description. Defaults to "".

    Returns:
        Dict: prediction results for the input data.
    """
    if not ray.is_initialized():
        runtime.initialize_ray()
        atexit.register(runtime.shutdown_ray)

    best_checkpoint = get_best_checkpoint(run_id=run_id)
    predictor = TorchPredictor.from_checkpoint(best_checkpoint)

    # Predict
    sample_ds = ray.data.from_items([{"title": title, "description": description, "tag": "other"}])
    results = predict_proba(ds=sample_ds, predictor=predictor)
    logger.info(json.dumps(results, cls=NumpyEncoder, indent=2))
    return results


if __name__ == "__main__":  # pragma: no cover, application
    app()
