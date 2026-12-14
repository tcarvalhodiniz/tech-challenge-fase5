"""Os notebooks precisam rodar todos no mesmo ambiente serverless."""

from pathlib import Path

import pytest

# Sem esse cabeçalho, a Databricks escolhe a versão do ambiente, e cada job pode usar um scikit-learn diferente
CABECALHO = """# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "4"
# ///
"""
NOTEBOOKS = sorted((Path(__file__).resolve().parents[1] / "notebooks").glob("*.py"))


@pytest.mark.parametrize("notebook", NOTEBOOKS, ids=lambda notebook: notebook.stem)
def test_notebook_fixa_o_ambiente(notebook):
    assert notebook.read_text(encoding="utf-8").startswith(CABECALHO)
