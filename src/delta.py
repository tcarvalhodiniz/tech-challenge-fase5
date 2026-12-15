"""Gravação de DataFrames do pandas como tabelas Delta no Unity Catalog.

O pyspark só é importado dentro das funções que gravam, para os testes locais não dependerem dele.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def valor_python(valor):
    """Converte nulos e tipos do numpy e do pandas para tipos nativos do Python."""
    if valor is None or valor is pd.NA or valor is pd.NaT:
        return None
    if isinstance(valor, np.generic):
        valor = valor.item()
    if isinstance(valor, float) and math.isnan(valor):
        return None
    if isinstance(valor, pd.Timestamp):
        return valor.to_pydatetime()
    return valor


def registros(df: pd.DataFrame, nomes: list[str]) -> list[tuple]:
    return [tuple(valor_python(v) for v in linha) for linha in df[nomes].itertuples(index=False, name=None)]


def estrutura(colunas: list[tuple[str, str, str]]):
    """StructType do Spark a partir de (nome, tipo, comentário); o comentário vai para o catálogo."""
    from pyspark.sql import types as T

    tipos = {
        "STRING": T.StringType(),
        "INT": T.IntegerType(),
        "BIGINT": T.LongType(),
        "DOUBLE": T.DoubleType(),
        "BOOLEAN": T.BooleanType(),
        "DATE": T.DateType(),
        "TIMESTAMP": T.TimestampType(),
    }
    return T.StructType([T.StructField(nome, tipos[tipo], True, {"comment": comentario}) for nome, tipo, comentario in colunas])


def gravar(spark, df: pd.DataFrame, colunas, tabela: str, comentario: str, modo: str = "overwrite") -> int:
    """Grava o DataFrame na tabela, com o comentário da tabela e de cada coluna."""
    nomes = [nome for nome, _, _ in colunas]
    sdf = spark.createDataFrame(registros(df, nomes), estrutura(colunas))
    escrita = sdf.write.mode(modo)
    if modo == "overwrite":
        escrita = escrita.option("overwriteSchema", "true")
    escrita.saveAsTable(tabela)
    texto = comentario.replace("\\", "\\\\").replace("'", "\\'")
    spark.sql(f"COMMENT ON TABLE {tabela} IS '{texto}'")
    return len(df)


def definir_chave(spark, tabela: str, colunas: list[str]) -> None:
    """Declara a chave primária no Unity Catalog, que passa a tratar a tabela como tabela de features.

    O catálogo registra a chave, mas não barra repetição. Quem garante isso é a conferência antes da gravação.
    """
    for coluna in colunas:
        spark.sql(f"ALTER TABLE {tabela} ALTER COLUMN {coluna} SET NOT NULL")
    spark.sql(f"ALTER TABLE {tabela} ADD CONSTRAINT {tabela.split('.')[-1]}_chave PRIMARY KEY ({', '.join(colunas)})")
