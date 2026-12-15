"""Registro do modelo aprovado no Unity Catalog.

Cada modelo aprovado vira uma versão numerada. O alias aponta para a versão em uso, e é por ele que o
deploy sabe qual versão colocar no ar.
"""

from __future__ import annotations

import mlflow
from mlflow import MlflowClient

from . import config, experimento

REGISTRO = "databricks-uc"
ALIAS = "aprovado"

DESCRICAO = (
    "Estima a chance de um aluno da Passos Mágicos estar na pedra Quartzo no ano seguinte, a partir dos indicadores do ano. "
    "Serve para montar uma lista de acompanhamento, que a equipe pedagógica revisa aluno por aluno. Não deve ser usado para negar "
    f"vaga ou bolsa, tirar aluno do programa nem avaliar professor. A versão em uso é a que tem o alias {ALIAS}."
)


def criar_versao(run_modelo: str, descricao: str, etiquetas: dict[str, str], nome: str = config.MODELO) -> int:
    """Registra o modelo do run como uma versão nova. Se o run já tem uma versão, devolve essa."""
    cliente = MlflowClient()
    do_run = [v.version for v in cliente.search_model_versions(f"name = '{nome}'") if v.run_id == run_modelo]
    versao = do_run[0] if do_run else mlflow.register_model(f"runs:/{run_modelo}/{experimento.ARTEFATO}", nome).version
    cliente.update_registered_model(nome, description=DESCRICAO)
    cliente.update_model_version(nome, versao, description=descricao)
    for chave, valor in etiquetas.items():
        cliente.set_model_version_tag(nome, versao, chave, str(valor))
    return int(versao)


def aprovar(versao: int, nome: str = config.MODELO) -> None:
    """Passa o alias para a versão. A anterior continua registrada, e para voltar é só mudar o alias de novo."""
    MlflowClient().set_registered_model_alias(nome, ALIAS, versao)
