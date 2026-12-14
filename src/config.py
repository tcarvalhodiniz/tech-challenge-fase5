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
# Hash do arquivo usado no projeto. Se a FIAP trocar a planilha, a ingestão para e avisa.
SHA256_BASE = "5012427bd235b7edf28746d771344c60481547c515b693e3771091b05b69fcd4"
ANOS = (2022, 2023, 2024, 2025)
ABAS = {ano: f"PEDE{ano}" for ano in ANOS}

TABELAS = {
    "raw": {ano: tabela(f"pede_raw_{ano}") for ano in ANOS},
    "prepared": tabela("pede_prepared"),
    "quarentena": tabela("pede_quarentena"),
    "checagens": tabela("qualidade_checagens"),
    "pares": tabela("pares_alvo"),
    "funil": tabela("pares_funil"),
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
