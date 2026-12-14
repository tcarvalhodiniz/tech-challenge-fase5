from datetime import date

import numpy as np
import pandas as pd

from src.delta import definir_chave, registros


def test_registros_viram_tipos_nativos_do_python():
    df = pd.DataFrame(
        {
            "inteiro": pd.array([1, None], dtype="Int64"),
            "decimal": [1.5, np.nan],
            "texto": ["x", None],
            "data": [date(2020, 1, 1), None],
        }
    )
    linhas = registros(df, ["inteiro", "decimal", "texto", "data"])

    assert linhas == [(1, 1.5, "x", date(2020, 1, 1)), (None, None, None, None)]
    assert type(linhas[0][0]) is int
    assert type(linhas[0][1]) is float


def test_chave_exige_colunas_preenchidas_antes_de_ser_declarada():
    class Spark:
        comandos = []

        def sql(self, comando):
            self.comandos.append(comando)

    definir_chave(Spark(), "cat.esq.features_alunos", ["id_aluno", "ano"])
    assert Spark.comandos == [
        "ALTER TABLE cat.esq.features_alunos ALTER COLUMN id_aluno SET NOT NULL",
        "ALTER TABLE cat.esq.features_alunos ALTER COLUMN ano SET NOT NULL",
        "ALTER TABLE cat.esq.features_alunos ADD CONSTRAINT features_alunos_chave PRIMARY KEY (id_aluno, ano)",
    ]
