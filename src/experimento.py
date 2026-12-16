"""Registro do treino, do quality gate, do teste do endpoint e do monitoramento no MLflow.

Cada treino cria um run principal, com os dados usados e a comparação, e dentro dele um run por modelo,
com os hiperparâmetros, as métricas e o modelo treinado. O run do modelo escolhido tem a etiqueta
`escolhido` e guarda também a análise de erros. O quality gate cria um run próprio, e as etiquetas ligam
esse run ao do modelo avaliado. O teste do endpoint e o monitoramento também criam runs, com a versão nas etiquetas.
"""

from __future__ import annotations

import os
import platform
from importlib.metadata import version
from pathlib import Path

import mlflow
import pandas as pd
from mlflow.data.delta_dataset_source import DeltaDatasetSource
from mlflow.models import ModelSignature
from mlflow.types import ColSpec, Schema

from . import avaliacao, config, contrato, features, modelo, treino, validacao
from .servico import Servico

ARTEFATO = "modelo"
# Versões que o endpoint precisa instalar iguais às do treino
PACOTES = ("mlflow", "scikit-learn", "pandas", "numpy", "scipy", "cloudpickle")
# A distância para o melhor modelo fica só na tabela da comparação
METRICAS = ("pr_auc", "roc_auc", "recall", "precisao", "brier", "risco_medio", "ganho", "media_pr_auc")


def preparar(experimento: str = config.EXPERIMENTO) -> None:
    """Aponta o MLflow para o experimento e cria a pasta dele no workspace, se ainda não existir."""
    if os.path.isdir("/Workspace"):
        os.makedirs(f"/Workspace{os.path.dirname(experimento)}", exist_ok=True)
    mlflow.autolog(disable=True)  # senão cada treino da validação cruzada viraria um run
    mlflow.set_experiment(experimento)


def versao_da_tabela(spark, tabela: str) -> int:
    """Versão atual da tabela Delta. Com ela, dá para ler depois os mesmos dados do treino."""
    return int(spark.sql(f"DESCRIBE HISTORY {tabela} LIMIT 1").collect()[0]["version"])


def origem(dados: pd.DataFrame, tabela: str, versao: int, alvo: str | None = None):
    """Uma tabela de entrada do treino, para aparecer no run como `pares_alvo@v13`.

    A versão precisa estar no nome. Quando duas versões têm o mesmo conteúdo e o mesmo nome, o MLflow
    reaproveita o primeiro registro, e o run apontaria para a versão antiga.
    """
    fonte = DeltaDatasetSource(delta_table_name=tabela, delta_table_version=versao)
    return mlflow.data.from_pandas(dados, source=fonte, name=f"{tabela.split('.')[-1]}@v{versao}", targets=alvo)


def assinatura() -> ModelSignature:
    """Colunas que o modelo recebe e devolve.

    Todos os campos entram como double. Se os inteiros entrassem como inteiros, o MLflow recusaria um
    campo vazio antes de ele chegar ao contrato, que responde com uma mensagem mais clara.
    """
    entradas = Schema([ColSpec("double", nome) for nome in features.ENTRADAS])
    saidas = Schema([ColSpec(tipo.lower(), nome) for nome, tipo, _ in modelo.SAIDAS])
    return ModelSignature(inputs=entradas, outputs=saidas)


def parametros_do_treino(pares: pd.DataFrame, versoes: dict[str, int]) -> dict:
    """O que é comum a todos os modelos e permite refazer o treino."""
    return {
        "features": ", ".join(features.FEATURES),
        "pares_de_treino": len(pares),
        "casos_de_quartzo": int(pares["alvo"].sum()),
        "anos_de_origem": ", ".join(str(ano) for ano in config.ANOS_TREINO),
        "semente": config.SEMENTE,
        "partes_da_validacao": validacao.PARTES,
        "sorteios_da_validacao": avaliacao.REPETICOES,
        "tamanho_da_lista": config.FRACAO_LISTA,
        "python": platform.python_version(),
        "scikit_learn": version("scikit-learn"),
        **{f"versao_{tabela.split('.')[-1]}": versao for tabela, versao in versoes.items()},
    }


def _guardar(artefatos: dict) -> None:
    """Tabelas viram CSV, e gráficos viram PNG."""
    for nome, conteudo in artefatos.items():
        if isinstance(conteudo, pd.DataFrame):
            mlflow.log_text(conteudo.to_csv(index=False), f"tabelas/{nome}.csv")
        else:
            mlflow.log_figure(conteudo, f"figuras/{nome}.png")


def _metricas(linha: pd.Series) -> dict[str, float]:
    return {nome: float(valor) for nome, valor in linha.items() if nome.startswith(METRICAS) and pd.notna(valor)}


def guardar_modelo(estimador, medias: pd.DataFrame) -> None:
    """O modelo completo, com o contrato, as médias do ano e o código de src/ junto."""
    mlflow.pyfunc.log_model(
        artifact_path=ARTEFATO, python_model=Servico(modelo.RiscoDeQuartzo(estimador, medias)),
        signature=assinatura(), input_example=contrato.exemplo(), code_paths=[str(Path(__file__).resolve().parent)],
        pip_requirements=[f"{pacote}=={version(pacote)}" for pacote in PACOTES],
    )


def registrar(
    comparacao: treino.Comparacao, escolhido: str, treinados: dict, medias: pd.DataFrame, parametros: dict, nome: str,
    dados=(), etiquetas: dict | None = None, artefatos: dict | None = None, artefatos_do_escolhido: dict | None = None,
) -> dict[str, str]:
    """Grava o run principal e um run por modelo. Devolve o id de cada um, com o principal em `treino`.

    `treinados` traz os candidatos já treinados com todos os pares. `artefatos` são as tabelas e os
    gráficos da comparação, e `artefatos_do_escolhido`, os da análise de erros.
    """
    etiquetas = {**(etiquetas or {}), "etapa": "treino"}
    modelos = comparacao.modelos.set_index("modelo")
    ids = {}
    with mlflow.start_run(run_name=nome, tags=etiquetas) as principal:
        ids["treino"] = principal.info.run_id
        for tabela in dados:
            mlflow.log_input(tabela, context="treino")
        mlflow.log_params(parametros)
        _guardar({"comparacao": comparacao.modelos, "busca": comparacao.busca, "medias_do_ano": medias.reset_index(), **(artefatos or {})})
        for modelo_, linha in modelos.iterrows():
            with mlflow.start_run(run_name=treino.TITULOS[modelo_], nested=True) as run:
                ids[modelo_] = run.info.run_id
                mlflow.set_tags({**etiquetas, "modelo": modelo_, "papel": linha["papel"], "escolhido": "sim" if modelo_ == escolhido else "nao"})
                mlflow.log_params(comparacao.parametros[modelo_])
                mlflow.log_metrics(_metricas(linha))
                if modelo_ in treinados:
                    for tabela in dados:  # a linhagem da versão registrada sai do run do modelo
                        mlflow.log_input(tabela, context="treino")
                    _guardar({"busca": comparacao.busca[comparacao.busca["modelo"] == modelo_]})
                    guardar_modelo(treinados[modelo_], medias)
                if modelo_ == escolhido:
                    _guardar(artefatos_do_escolhido or {})
        # O run principal repete as métricas do escolhido, para comparar um treino com outro
        mlflow.set_tags({"modelo_escolhido": escolhido, "run_escolhido": ids[escolhido]})
        mlflow.log_metrics(_metricas(modelos.loc[escolhido]))
    return ids


def treino_para_avaliar(run_principal: str = "", experimento: str = config.EXPERIMENTO):
    """O run principal do treino e o run do modelo que ele escolheu. Sem um id, vale o último treino que terminou."""
    if run_principal:
        principal = mlflow.get_run(run_principal)
    else:
        runs = mlflow.search_runs(
            experiment_names=[experimento], filter_string="tags.etapa = 'treino' and attributes.status = 'FINISHED'",
            order_by=["attributes.start_time DESC"], output_format="list",
        )
        principal = next((run for run in runs if "run_escolhido" in run.data.tags), None)
        if principal is None:
            raise RuntimeError("Nenhum treino terminado no experimento. Rode o job treino antes do quality gate.")
    return principal, mlflow.get_run(principal.data.tags["run_escolhido"])


def registrar_gate(
    criterios: pd.DataFrame, decisao: str, run_modelo: str, nome: str, dados=(), etiquetas: dict | None = None, medidas: dict | None = None,
    artefatos: dict | None = None,
) -> str:
    """Grava um run com a medida no teste e anota a decisão no run do modelo. Devolve o id do run novo."""
    valores = {**dict(zip(criterios["criterio"], criterios["valor"])), **{f"teste_{medida}": valor for medida, valor in (medidas or {}).items()}}
    with mlflow.start_run(run_name=nome, tags={**(etiquetas or {}), "etapa": "quality_gate", "decisao": decisao, "run_modelo": run_modelo}) as run:
        for tabela in dados:
            mlflow.log_input(tabela, context="teste")
        mlflow.log_params({f"limite_{criterio}": limite for criterio, limite in zip(criterios["criterio"], criterios["limite"])})
        mlflow.log_metrics({medida: float(valor) for medida, valor in valores.items() if pd.notna(valor)})
        _guardar({"criterios": criterios, **(artefatos or {})})
    cliente = mlflow.MlflowClient()
    cliente.set_tag(run_modelo, "quality_gate", decisao)
    cliente.set_tag(run_modelo, "run_quality_gate", run.info.run_id)
    return run.info.run_id


def _registrar_etapa(etapa: str, nome: str, etiquetas: dict[str, str], medidas: dict, artefatos: dict) -> str:
    with mlflow.start_run(run_name=nome, tags={**etiquetas, "etapa": etapa}) as run:
        mlflow.log_metrics({medida: float(valor) for medida, valor in medidas.items() if pd.notna(valor)})
        _guardar(artefatos)
    return run.info.run_id


def registrar_teste_do_endpoint(nome: str, etiquetas: dict[str, str], medidas: dict, artefatos: dict) -> str:
    """Grava um run com o teste do endpoint: o contrato, os tempos e a resposta aos alunos inventados."""
    return _registrar_etapa("deploy", nome, etiquetas, medidas, artefatos)


def registrar_monitoramento(nome: str, etiquetas: dict[str, str], medidas: dict, artefatos: dict) -> str:
    """Grava um run com os sinais do monitoramento: as medidas de cada ano, a tabela da deriva e o gráfico."""
    return _registrar_etapa("monitoramento", nome, etiquetas, medidas, artefatos)
