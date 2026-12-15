# Dados e qualidade

Este documento descreve de onde vêm os dados, como eles são gravados na Databricks, o que muda
entre a planilha e a tabela usada pelo modelo, quais checagens de qualidade rodam a cada execução
do pipeline e como o mesmo aluno é acompanhado de um ano para outro.

## 1. Fonte

A fonte é a planilha `BASE DE DADOS PEDE - DATATHON.xlsx`, do
[repositório público da FIAP](https://github.com/FIAP/Pos_Tech_DTAT/tree/main/Fase%205/Datathon),
com uma aba por ano, de PEDE2022 a PEDE2025.

| Aba | Alunos | Colunas |
|---|---|---|
| PEDE2022 | 860 | 42 |
| PEDE2023 | 1.014 | 48 |
| PEDE2024 | 1.156 | 50 |
| PEDE2025 | 1.062 | 51 |

O hash SHA-256 do arquivo que usei é
`5012427bd235b7edf28746d771344c60481547c515b693e3771091b05b69fcd4`. A ingestão confere esse
hash e para se o arquivo for outro, porque todas as regras abaixo foram conferidas nessa versão.

## 2. Tabelas no Unity Catalog

Tudo fica no schema `workspace.passos_magicos`. O job `passos-magicos-pipeline-dados` tem quatro
tarefas, uma para cada notebook: `ingestao_raw` (`01_ingestao_raw`), `qualidade_prepared`
(`02_qualidade_prepared`), `alvo_e_pares` (`03_alvo_e_pares`) e `features` (`05_features`).

| Objeto | O que guarda | Como é gravado |
|---|---|---|
| Volume `landing` | a planilha original | só quando ainda não existe |
| `pede_raw_2022` a `pede_raw_2025` | cada aba como veio, com todas as colunas em texto | sobrescrito a cada execução |
| `pede_prepared` | um registro por aluno e ano, com as mesmas colunas em todos os anos | sobrescrito a cada execução |
| `pede_quarentena` | linhas reprovadas nas checagens bloqueantes, com o motivo | sobrescrito a cada execução |
| `qualidade_checagens` | a contagem de cada checagem, por execução e ano | acrescentado a cada execução |
| `pares_alvo` | um par de anos seguidos por linha: indicadores do ano de origem e alvo do ano seguinte | sobrescrito a cada execução |
| `pares_funil` | quantos alunos restam em cada etapa da montagem dos pares | sobrescrito a cada execução |
| `features_alunos` | entradas e features do modelo, uma linha por aluno e ano | sobrescrito a cada execução |
| `quality_gate` | o modelo medido no teste, uma linha por critério ([quality_gate.md](quality_gate.md)) | acrescentado a cada execução do job `promocao` |

Nas tabelas raw, cada coluna leva no comentário o nome original da planilha, e cada linha leva
a linha da aba de origem, o hash do arquivo, o id da execução do job e o horário da gravação.
Assim qualquer valor da prepared pode ser rastreado até a célula da planilha.

## 3. Dados pessoais

Os nomes dos alunos já vêm trocados por "Aluno-N" na fonte. A aba de 2025 traz o primeiro nome
real dos avaliadores (nos outros anos eles aparecem como "Avaliador-N"). As colunas de nome do
aluno e de avaliador são descartadas na ingestão, antes de qualquer tabela ser gravada.

A data de nascimento fica na prepared por um motivo só: o RA recomeça em 2025, e é a data de
nascimento, junto com o gênero e o INDE, que liga o aluno de 2024 ao de 2025. Da `pares_alvo` em
diante, nenhuma tabela tem o ano ou a data de nascimento.

Nessas tabelas o aluno é identificado por um `id_aluno` que vale para os quatro anos (seção 8). Ele
usa o número do RA, que já é um código sem nome. Mantive essa ligação de propósito: quem recebe a
lista de alunos em risco precisa conseguir achar cada um na planilha.

## 4. Da raw para a prepared

| Assunto | Como veio | Como fica |
|---|---|---|
| Nomes de coluna | 2022 usa `INDE 22`, `Defas`, `Matem`, `Idade 22`, `Ano nasc`; de 2023 em diante, `INDE 2023`, `Defasagem`, `Mat`, `Idade`, `Data de Nasc` | um nome só por coluna (`inde`, `defasagem`, `nota_mat`...) |
| Fase | 2022: 0 a 7; 2023: `ALFA` e `FASE 1` a `FASE 8`; 2024 e 2025: número com a turma (`3B`) e `ALFA` | número, com ALFA = 0 |
| Fase ideal | texto, como `ALFA (1° e 2° ano)` e `Fase 8 (Universitários)` | número |
| Gênero | `Menina`/`Menino` em 2022, `Feminino`/`Masculino` depois | `F`/`M` |
| Pedra | `Ágata` em 2022, `Agata` depois; `INCLUIR` em 38 alunos de 2024 | `Quartzo`, `Ágata`, `Ametista`, `Topázio`; `INCLUIR` vira nulo |
| INDE | em 2024 vem como texto, com `INCLUIR` nos mesmos 38 alunos | número |
| Instituição de ensino | 2022: `Escola Pública`, `Rede Decisão`, `Escola JP II`; depois, `Pública`, quatro variações de `Privada`, `Concluiu o 3º EM`, `Bolsista Universitário` e `Nenhuma das opções acima` | `publica`, `privada`, `concluiu_em`, `universitario`, `outra` |
| Histórico | a aba de cada ano traz o INDE e a pedra do ano anterior (`INDE 22` na aba de 2023, `INDE 24` na de 2025) | `inde_ano_anterior` e `pedra_ano_anterior` |

Rede Decisão e Escola JP II são escolas particulares parceiras, por isso entram como `privada`.

Algumas colunas ficam só na raw. Classificações e recomendações dos avaliadores (`Cg`, `Cf`,
`Ct`, `Rec Av1` a `Rec Av4`, `Rec Psicologia`, `Destaque`), `Indicado` e `Atingiu PV` só estão
preenchidas em 2022. `Turma`, `Escola` e `Ativo/ Inativo` não ajudam a comparar alunos entre
anos (a última tem o mesmo valor em todas as linhas).

### Escala de fases de 2025

Em 2025 a Passos Mágicos passou a ter uma fase por ano escolar. A Fase 2 de 2024 cobre o 5º e o
6º ano; em 2025, a Fase 3 é o 5º ano e a Fase 4 é o 6º. Pelo documento
`PEDE_ Pontos importantes - 2025.pdf`, que acompanha a base no repositório da FIAP, a escala nova
vai da fase 0 (Alfa) à 10 (3º ano do ensino médio), mais a 11 (Casa Mágica), a 12
(universitários) e a 13 (formados). A aba de 2025 tem alunos até a fase 11. Por isso fase, fase
ideal e defasagem de 2025 não são comparáveis com as dos anos anteriores, e a coluna
`escala_fase` marca a escala de cada linha (`ate_2024` ou `desde_2025`).

Os pares de treino e de teste saem de 2022, 2023 e 2024, todos na escala antiga, e a previsão para 2026
usa os dados de 2025, na escala nova. Para o modelo valer nas duas, ele usa o atraso do aluno em anos
em vez da defasagem em fases. A conta está em [features.md](features.md).

Os rótulos de 2022 também são diferentes nas primeiras fases: a Alfa cobre o 2º e o 3º ano, e a fase 1,
o 4º. Em 2023 e 2024, a Alfa cobre o 1º e o 2º, e a fase 1, o 3º e o 4º. Mesmo assim, a idade usada para
definir a fase ideal é a mesma nas abas de 2022 e de 2023.

### Idade

Na aba de 2022, a idade é a que o aluno completa no ano. Nas outras, é a que ele tinha perto de
novembro, e cerca de 15% dos alunos aparecem com um ano a menos do que teriam pela conta de 2022. A
prepared guarda o valor de cada aba. Nas features, a idade é calculada pelo ano de nascimento, do mesmo
jeito nos quatro anos.

### Ano de ingresso

Nas abas de 2024 e 2025, o ano de ingresso mais antigo é 2021. Nas de 2022 e 2023, ele vai até 2016.
Dos 765 alunos que estão em 2023 e em 2024, 189 entraram antes de 2021 pela aba de 2023 e aparecem
com 2021 na de 2024. A prepared guarda o valor de cada aba. Para comparar os anos, o tempo no
programa precisa ser limitado a 3 anos, que é o máximo que a aba de 2024 permite calcular.

### Casa Mágica (fase 11 de 2025)

A Casa Mágica tem metodologia própria. Em 2025, o INDE dos 30 alunos dessa fase não usa o IAN e
dá peso maior ao IDA: 0,5 × IDA + 0,1 × (IEG + IAA + IPS + ITP + OE). O ITP (interpessoal e
intrapessoal) substitui o IPP, e o OE (orientação de estudos) substitui o IPV. A planilha não
tem colunas próprias para eles: nessas linhas, a coluna IPP traz o ITP e a coluna IPV traz o OE.
Lendo assim, o INDE bate com a fórmula nos 30 alunos.

A prepared mantém esses valores nas colunas `ipp` e `ipv`, e o dicionário registra a exceção.
Para o modelo, o IPP e o IPV dessas linhas não medem a mesma coisa que nos outros alunos.

## 5. Correções conferidas

### Datas de nascimento de 2023

Na aba de 2023 a data de nascimento veio em dois formatos. 615 linhas têm texto no formato
americano (mês/dia/ano), e em todas elas o dia é maior que 12. As outras 399 vieram como data do
Excel, e em todas elas o dia é no máximo 12. É o sinal de que o Excel leu essas datas com dia e
mês invertidos. Conferi de dois jeitos:

- com a troca desfeita, a idade informada na planilha fica coerente com a data de nascimento
  nas 399 linhas; sem desfazer, só em 87% delas;
- dos 765 alunos que aparecem em 2023 e em 2024, 756 têm a mesma data nas duas abas. Os outros 9
  diferem em dias ou anos, o que parece erro de digitação na fonte, e ficaram como estão.

### Idade de 2023

Nas mesmas 399 linhas a idade foi gravada como data: `1900-01-08` quer dizer 8 anos (o número 8
formatado como data no Excel). A prepared usa o número.

### Valores um pouco acima de 10

Em 2024, 122 valores de IAA vieram como 10,002, e em 2023, 26 valores de IPV vieram como 10,01.
Considero arredondamento da fonte e levo esses valores para 10. A tolerância é de 0,05; qualquer
valor acima de 10,05 ou abaixo de 0 vai para a quarentena.

## 6. Checagens de qualidade

Cada checagem tem um tipo. As bloqueantes mandam a linha para a quarentena. Os ajustes corrigem
o valor e registram a correção. Os avisos deixam a linha seguir e registram a contagem. O perfil
só mede, para acompanhar a base de uma execução para outra.

| Checagem | Tipo | O que verifica |
|---|---|---|
| `ra_invalido` | bloqueante | RA vazio ou fora do padrão `RA-número` |
| `ra_repetido_no_ano` | bloqueante | duplicidade: o mesmo RA mais de uma vez no mesmo ano |
| `valor_fora_de_0_a_10` | bloqueante | indicador, nota ou INDE fora da escala, depois da tolerância |
| `valor_nao_reconhecido:<coluna>` | ajuste | tipos: valor preenchido que não é do tipo ou da lista esperada (texto em coluna numérica, rótulo desconhecido) e virou nulo, com exemplos |
| `data_nascimento_dia_e_mes_trocados` | ajuste | datas de 2023 lidas com dia e mês invertidos |
| `idade_formatada_como_data` | ajuste | idade gravada como data |
| `arredondamento_acima_de_10:<coluna>` | ajuste | valores entre 10 e 10,05 levados para 10 |
| `idade_fora_da_faixa` | aviso | idade fora de 5 a 30 anos |
| `ano_ingresso_fora_da_faixa` | aviso | ano de ingresso depois do ano da PEDE ou antes do nascimento |
| `fase_fora_da_escala` | aviso | fase ou fase ideal fora de 0 a 9 (até 2024) ou de 0 a 13 (desde 2025) |
| `idade_incoerente_com_nascimento` | aviso | idade diferente do ano da PEDE menos o ano de nascimento, com tolerância de 1 |
| `defasagem_diferente_de_fase_menos_ideal` | aviso | defasagem da planilha diferente de fase menos fase ideal |
| `pedra_diferente_do_corte_de_quartzo` | aviso | pedra Quartzo sem INDE abaixo de 6, ou o contrário |
| `possivel_aluno_repetido` | aviso | duplicidade: outro RA no mesmo ano com gênero, nascimento, ano de ingresso, indicadores e INDE iguais |
| `inde_diferente_da_formula` | aviso | INDE diferente, em mais de 0,02, da fórmula da PEDE para a fase do aluno (a Casa Mágica tem a sua) |
| `linhas_no_ano` | perfil | alunos no ano |
| `inde_conferido_pela_formula` | perfil | linhas com INDE que puderam ser conferidas pela fórmula (é preciso ter todos os indicadores dela) |
| `nulos:<coluna>` | perfil | nulos em gênero, idade, ingresso, escola, fase, fase ideal, defasagem, nos sete indicadores, no INDE e na pedra |
| `pedra:<pedra>` | perfil | alunos em cada pedra, de onde vem o alvo |

Os tipos de cada coluna da prepared ficam fixos no esquema gravado no catálogo (seção 9). Se um
valor não couber no tipo, a gravação falha.

Linhas com falha bloqueante vão para `pede_quarentena`. Se mais de 2% das linhas cair na
quarentena, o job para antes de atualizar a prepared, e a versão anterior continua valendo.
O registro das checagens e a quarentena são gravados antes dessa decisão, para o problema
ficar visível.

## 7. Resultado na base atual

A prepared tem 4.092 linhas, e nenhuma foi para a quarentena. Nenhuma idade, ano de ingresso ou
fase ficou fora da faixa plausível.

| Ano | Linhas | Ajustes | Avisos |
|---|---|---|---|
| 2022 | 860 | nenhum | nenhum |
| 2023 | 1.014 | 399 datas destrocadas, 399 idades convertidas, 26 IPV de 10,01 | nenhum |
| 2024 | 1.156 | 122 IAA de 10,002, 38 INDE e 38 pedras `INCLUIR` | 2 defasagens diferentes de fase menos fase ideal |
| 2025 | 1.062 | nenhum | 1 pedra diferente do corte de Quartzo, 35 defasagens diferentes, 2 linhas de um possível aluno repetido |

Nulos que importam para o modelo, em porcentagem das linhas do ano:

| Coluna | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|
| INDE e pedra | 0 | 8,2 | 8,8 | 0 |
| IAA, IPS, IPV | 0 | 6,2 a 7,5 | 8,8 | 0 |
| IEG | 0 | 7,5 | 0 | 0 |
| IDA | 0 | 7,6 | 8,7 | 0 |
| IPP | 100 (não existe) | 7,5 | 8,8 | 0 |
| Nota de inglês | 67,1 | 67,1 | 59,0 | 55,2 |
| INDE do ano anterior | 100 | 40,8 | 40,3 | 29,0 |

Os universitários e os formados (fases 8 e 9 da escala antiga) não têm INDE e são a maior parte
dos alunos sem INDE: em 2024, os 102 estão nessas fases e têm zero avaliações registradas; em
2023, 63 dos 83 estão na fase 8, e os outros 20 estão nas fases 2, 4 e 7. O IPP não existe na aba
de 2022. A nota de inglês só existe em algumas fases (em 2023, da fase 3 à 7; em 2025, da 4 à 10).

O INDE bate com a fórmula da PEDE em todas as linhas em que dá para conferir, com diferença de no
máximo 0,015: 931 em 2023, 1.054 em 2024 e 1.062 em 2025 (na Casa Mágica, com a fórmula dela). Em
2022 não dá para conferir, porque a aba não tem o IPP. Se a fórmula for a mesma, o IPP que falta
ficaria entre 0 e 9,1 em 859 das 860 linhas, o que sugere que ele entrou no cálculo de 2022 sem
ser publicado na planilha.

Distribuição das pedras (alunos com pedra no ano):

| Pedra | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|
| Quartzo | 132 (15,3%) | 72 (7,7%) | 112 (10,6%) | 125 (11,8%) |
| Ágata | 250 (29,1%) | 246 (26,4%) | 225 (21,3%) | 243 (22,9%) |
| Ametista | 348 (40,5%) | 381 (40,9%) | 391 (37,1%) | 354 (33,3%) |
| Topázio | 130 (15,1%) | 232 (24,9%) | 326 (30,9%) | 340 (32,0%) |

A proporção de Quartzo muda bastante de um ano para outro (de 7,7% a 15,3%). Isso pesa na
validação temporal: o modelo é treinado com destinos em 2023 e 2024 e testado com destino em 2025.

Três avisos merecem nota:

- O aviso de pedra em 2025 é um aluno com INDE exatamente 6,0 classificado como Quartzo. Em
  todos os outros casos dos quatro anos, Quartzo é o mesmo que INDE abaixo de 6. Por isso o alvo
  do modelo vai usar a própria pedra do ano seguinte.
- Das 35 defasagens de 2025 que não batem, 30 são de alunos na fase 11 (Casa Mágica), que
  aparecem com defasagem de 1 a 3 mesmo estando na fase ideal.
- Os 2 avisos de possível aluno repetido são o RA-325 (fase 2) e o RA-536 (fase 3) de 2025:
  mesma data de nascimento, gênero, ano de ingresso, indicadores, notas e INDE (8,54). É o único
  caso nos quatro anos, e os dois se ligam ao mesmo aluno de 2024. Não dá para saber qual RA está
  certo, então as duas linhas ficam na prepared, e o aluno entra uma vez só nos pares (seção 8).

Dois indicadores também merecem cuidado, mesmo sem erro de digitação. Em 2023, 28% dos alunos têm IPS
abaixo de 3 e 20% têm IAA igual a zero, muito mais que nos outros anos. A
[análise exploratória](analise_exploratoria.md) mostra as distribuições e o que fiz com isso.

## 8. O mesmo aluno em anos diferentes

O modelo precisa saber onde o aluno estava em um ano e onde ficou no seguinte. De 2022 a 2024 o RA é
o mesmo, e basta ele para ligar as abas. Em 2025 a numeração recomeça: o RA-1 de 2025 é outra pessoa.

Para ligar 2024 a 2025, uso três informações que aparecem nas duas abas: gênero, data de nascimento e
INDE de 2024. Só com gênero e nascimento, 117 alunos de 2025 teriam mais de um candidato; o INDE
resolve todos. Os 754 alunos de 2025 que têm o INDE de 2024 preenchido foram ligados, sem nenhum caso
em aberto. Os outros 308 não têm INDE de 2024 na aba, e 295 deles entraram no programa em 2025.

Cada aluno recebe um `id_aluno` que vale para os quatro anos: `A-n` é o RA-n de 2022 a 2024, e `B-n` é
o RA-n de quem só aparece em 2025. O RA-325 e o RA-536 de 2025, que são o mesmo aluno, ficam com o
mesmo id. Como as duas linhas têm a mesma pedra, o par é mantido uma vez.

Conferi as ligações com informações que não foram usadas para ligar:

- nos pares ligados pelo RA (2022 → 2023 e 2023 → 2024), a aba do ano seguinte registra o INDE do ano
  anterior, e ele é igual ao INDE da origem em todos os 1.248 pares;
- nos 754 alunos ligados entre 2024 e 2025, o ano de ingresso é o mesmo em 752, e os outros dois
  diferem em um ano.

O notebook `03_alvo_e_pares` repete a conferência do INDE a cada execução, junto com outras quatro:
aluno repetido no mesmo ano, destino que não é o ano seguinte, origem sem INDE e alvo diferente da
pedra publicada. Se algum par falhar, o job para e a tabela não é atualizada.

Quem entra nos pares, o alvo e a divisão entre treino e teste estão em [problema.md](problema.md).

## 9. Dicionário da `pede_prepared`

| Coluna | Tipo | Descrição |
|---|---|---|
| `ano` | INT | Ano da PEDE |
| `ra` | STRING | Registro do aluno na aba do ano. Em 2025 a numeração recomeça |
| `genero` | STRING | F ou M |
| `ano_nascimento` | INT | Ano de nascimento |
| `data_nascimento` | DATE | Data de nascimento (2023 a 2025), usada só para ligar 2024 a 2025 |
| `idade` | INT | Idade informada na planilha |
| `ano_ingresso` | INT | Ano de entrada na Passos Mágicos. Em 2024 e 2025, quem entrou antes de 2021 aparece como 2021 |
| `tipo_escola` | STRING | publica, privada, concluiu_em, universitario ou outra |
| `escala_fase` | STRING | ate_2024 (fases 0 a 9) ou desde_2025 (fases 0 a 13) |
| `fase` | INT | Fase do aluno, 0 para ALFA, na escala do ano |
| `fase_ideal` | INT | Fase ideal para a idade, 0 para ALFA, na escala do ano |
| `defasagem` | INT | Fase menos fase ideal, como veio na planilha |
| `n_avaliacoes` | INT | Número de avaliações do aluno no ano |
| `iaa` | DOUBLE | Indicador de autoavaliação |
| `ieg` | DOUBLE | Indicador de engajamento |
| `ips` | DOUBLE | Indicador psicossocial |
| `ipp` | DOUBLE | Indicador psicopedagógico. Não existe em 2022; na fase 11 de 2025 (Casa Mágica) traz o ITP |
| `ida` | DOUBLE | Indicador de desempenho acadêmico |
| `ipv` | DOUBLE | Indicador de ponto de virada. Na fase 11 de 2025 (Casa Mágica) traz o OE |
| `ian` | DOUBLE | Indicador de adequação de nível |
| `nota_mat` | DOUBLE | Nota de matemática |
| `nota_por` | DOUBLE | Nota de português |
| `nota_ing` | DOUBLE | Nota de inglês (só parte dos alunos tem) |
| `inde` | DOUBLE | Índice de desenvolvimento educacional do ano |
| `pedra` | STRING | Quartzo, Ágata, Ametista ou Topázio |
| `inde_ano_anterior` | DOUBLE | INDE do ano anterior, como registrado na aba do ano |
| `pedra_ano_anterior` | STRING | Pedra do ano anterior, como registrada na aba do ano |
| `_linha` | INT | Linha na aba de origem, para rastrear até a tabela raw |

As descrições acima também ficam como comentário de cada coluna no Unity Catalog.

## 10. Dicionário da `pares_alvo`

A tabela leva todas as colunas da prepared do ano de origem, menos `ra`, `ano_nascimento` e
`data_nascimento`, e acrescenta estas:

| Coluna | Tipo | Descrição |
|---|---|---|
| `id_aluno` | STRING | Aluno nos quatro anos: A-n é o RA-n de 2022 a 2024; B-n é o RA-n de quem só aparece em 2025 |
| `ano` | INT | Ano de origem, de onde saem as entradas do modelo |
| `conjunto` | STRING | treino (origem em 2022 e 2023) ou teste (origem em 2024) |
| `_linha` | INT | Linha do aluno na aba do ano de origem |
| `ano_destino` | INT | Ano seguinte. Daqui para baixo, nada pode ser entrada do modelo |
| `inde_destino` | DOUBLE | INDE do ano seguinte |
| `pedra_destino` | STRING | Pedra do ano seguinte, como publicada na planilha |
| `alvo` | INT | 1 se o aluno está em Quartzo no ano seguinte, 0 se está em outra pedra |
| `_linha_destino` | INT | Linha do aluno na aba do ano seguinte |

O dicionário da `features_alunos` está em [features.md](features.md).
