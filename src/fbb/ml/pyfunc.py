"""MLflow pyfunc wrappers for the projection models. Kept apart so fbb.ml.baseline imports without mlflow."""
from __future__ import annotations

from importlib.metadata import version

import mlflow.pyfunc
import pandas as pd

from fbb.ml.baseline import V0, V0Bar


def pip_requirements() -> list[str]:
    """What loading a model needs, pinned to this environment (MLflow's inference is slow and over-broad).
    The fbb package itself is not on PyPI: load models from a checkout of this repo, at the run's git_sha tag."""
    return [f"{p}=={version(p)}" for p in ("mlflow", "pandas", "numpy", "pyarrow")]


class V0PyFunc(mlflow.pyfunc.PythonModel):
    """v0 (or the V0Bar) as a pyfunc: input = fbb.ml.baseline.inputs() rows, output = p_play and the line."""

    def __init__(self, v0: V0 | V0Bar):
        self.v0 = v0

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        return self.v0.predict(model_input)
