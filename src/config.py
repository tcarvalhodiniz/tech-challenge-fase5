"""Configuração central: nomes no Unity Catalog, fonte dos dados e regra do alvo."""

# Unity Catalog
CATALOGO = "workspace"
SCHEMA = "passos_magicos"
VOLUME = "landing"
CAMINHO_VOLUME = f"/Volumes/{CATALOGO}/{SCHEMA}/{VOLUME}"


def tabela(nome: str) -> str:
    """Nome completo de uma tabela do projeto no Unity Catalog."""
    return f"{CATALOGO}.{SCHEMA}.{nome}"


# Fonte: planilha da PEDE no repositório público da FIAP
URL_BASE = (
    "https://raw.githubusercontent.com/FIAP/Pos_Tech_DTAT/main/Fase%205/Datathon/"
    "BASE%20DE%20DADOS%20PEDE%20-%20DATATHON.xlsx"
)
ARQUIVO_BASE = "BASE DE DADOS PEDE - DATATHON.xlsx"
ANOS = (2022, 2023, 2024, 2025)

TABELAS = {
    "raw": {ano: tabela(f"pede_raw_{ano}") for ano in ANOS},
    "prepared": tabela("pede_prepared"),
    "pares": tabela("pares_treino"),
    "inferencias": tabela("inferencias"),
}

# Indicadores da PEDE
INDICADORES = ("IAN", "IDA", "IEG", "IAA", "IPS", "IPP", "IPV")

# Alvo: aluno na pedra Quartzo (INDE abaixo de 6) no ano seguinte
CORTE_QUARTZO = 6.0

# Validação temporal pelo ano de origem do par
ANOS_TREINO = (2022, 2023)
ANO_TESTE = 2024

# MLflow e deploy
EXPERIMENTO = "/Shared/passos-magicos/risco-quartzo"
MODELO = tabela("risco_quartzo")
ENDPOINT = "risco-quartzo"
