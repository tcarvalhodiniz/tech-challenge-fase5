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
    "features": tabela("features_alunos"),
    "gate": tabela("quality_gate"),
    "inferencias": tabela("inferencias"),
    "monitoramento": tabela("monitoramento"),
}

# Indicadores da PEDE
INDICADORES = ("IAN", "IDA", "IEG", "IAA", "IPS", "IPP", "IPV")

# Alvo: aluno na pedra Quartzo (INDE abaixo de 6) no ano seguinte
CORTE_QUARTZO = 6.0

# Validação temporal pelo ano de origem do par
ANOS_TREINO = (2022, 2023)
ANO_TESTE = 2024
SEMENTE = 42

# Lista de acompanhamento: parte dos alunos, do maior para o menor risco, que a equipe olharia de perto
FRACAO_LISTA = 0.20

# Chance mínima de cada faixa de risco; abaixo de 5% é risco baixo. Nos pares de treino, 15% separa cerca
# de um quinto dos alunos, o tamanho da lista, e 5% separa a metade de menor risco.
FAIXAS = {"alto": 0.15, "médio": 0.05}

# Critérios do quality gate. Foram definidos antes do treino, com base só nos pares de treino, e são
# medidos uma vez no teste. A justificativa de cada um está em docs/problema.md.
CRITERIOS = {
    "pr_auc_acima_da_regra_simples": 0.0,  # ganho sobre ordenar os alunos pelo INDE do ano
    "recall_minimo_na_lista": 0.50,
    "recall_minimo_na_lista_por_genero": 0.40,
    "ganho_minimo_de_brier": 0.0,  # sobre prever para todos a taxa de Quartzo do treino
}

# Monitoramento: a partir de quanto cada sinal pede atenção e a partir de quanto é alerta. O PSI segue a
# regra usual (abaixo de 0,10 a distribuição é estável; de 0,25 em diante mudou). As justificativas estão em
# docs/monitoramento.md.
MONITORAMENTO = {
    "psi": {"atenção": 0.10, "alerta": 0.25},
    "parte_recusada": {"atenção": 0.01, "alerta": 0.05},  # alunos do ano que o contrato recusaria
    "diferenca_da_chance": {"atenção": 0.05, "alerta": 0.10},  # chegaram a Quartzo menos a chance média prevista
}

# MLflow e deploy
EXPERIMENTO = "/Shared/passos-magicos/risco-quartzo"
MODELO = tabela("risco_quartzo")
ENDPOINT = "risco-quartzo"
APP = "risco-quartzo-app"
