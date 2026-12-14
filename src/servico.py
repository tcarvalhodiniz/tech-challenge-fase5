"""O modelo no formato do MLflow. Fica em um arquivo só dele para o resto do projeto não depender do MLflow."""

from __future__ import annotations

import mlflow
import pandas as pd
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import INVALID_PARAMETER_VALUE

from .modelo import EntradaInvalida, RiscoDeQuartzo


class Servico(mlflow.pyfunc.PythonModel):
    """Passa a entrada para o modelo e transforma entrada inválida em erro 400, com o motivo."""

    def __init__(self, modelo: RiscoDeQuartzo):
        self.modelo = modelo

    def predict(self, context, model_input: pd.DataFrame, params: dict | None = None) -> pd.DataFrame:
        try:
            return self.modelo.prever(model_input)
        except EntradaInvalida as erro:
            raise MlflowException(str(erro), error_code=INVALID_PARAMETER_VALUE) from erro
