# Definição do problema

Este documento registra o que o modelo prevê, para quais alunos, em que momento e como ele vai ser
avaliado. Os critérios de aprovação da seção 7 foram definidos antes de qualquer treino, olhando só
os pares de treino.

## 1. Objetivo e uso

Quando a PEDE de um ano fecha, a equipe da Passos Mágicos sabe quem está em Quartzo naquele ano. O
modelo responde a uma pergunta que a pesquisa não responde: entre os alunos de hoje, quem tem mais
chance de estar em Quartzo no ano que vem?

A hipótese de uso é uma lista de acompanhamento. No começo do ano letivo, a equipe pedagógica recebe
os alunos em ordem de risco e começa por eles a conversa sobre reforço, engajamento e apoio
psicossocial. A decisão sobre cada aluno continua com a equipe, que conhece o contexto que os dados
não mostram.

Trabalho com uma lista de 20% dos alunos. A base não informa a capacidade da equipe, então esse
número é uma suposição minha, e fica em um parâmetro só (`FRACAO_LISTA`, em `src/config.py`).

O resultado não deve ser usado para negar vaga ou bolsa, tirar aluno do programa nem avaliar
professor.

## 2. Alvo

O alvo vale 1 se a pedra do aluno no ano seguinte é Quartzo, e 0 se é Ágata, Ametista ou Topázio.

Escolhi Quartzo por três motivos: é a faixa mais baixa de uma classificação que a própria associação
usa, existe nos quatro anos da base e tem o mesmo corte em todos eles (INDE abaixo de 6). Uso a pedra
publicada na planilha em vez de recalcular pelo INDE. A diferença entre as duas formas é de um aluno,
que em 2025 tem INDE 6,0 e aparece como Quartzo.

Também avaliei outros alvos:

| Alvo | Por que ficou de fora |
|---|---|
| Atingir o ponto de virada | O registro (`Atingiu PV`) só existe em 2022, e equivale a ter IPV de 8,375 ou mais. Com esse mesmo corte, a parte dos alunos acima dele seria de 13% em 2022, 35% em 2023, 15% em 2024 e 29% em 2025. A medida muda demais de um ano para outro, e eu estaria criando um rótulo que a associação não registrou |
| Cair de pedra | Junta situações diferentes. Dos 314 casos do treino, 94 são de Topázio para Ametista, que continua sendo uma faixa boa |
| Aumentar a defasagem | A escala de fases mudou em 2025, então o teste mediria outra coisa |
| Sair do programa | A base não traz o motivo da saída. Pode ser conclusão, mudança de cidade ou desistência |

## 3. População e unidade de análise

Cada exemplo é um par: um aluno em um ano (origem), com os indicadores desse ano, e a pedra dele no
ano seguinte (destino). O mesmo aluno pode aparecer em mais de um par, um para cada ano de origem.

Entram os alunos que têm INDE no ano de origem e pedra no ano seguinte. Três grupos ficam de fora,
no treino e também na hora de usar o modelo:

- universitários e formados, que não têm INDE;
- alunos da Casa Mágica (fase 11 de 2025), que já saíram dos programas regulares e têm um INDE
  calculado com outra fórmula.

| Etapa | 2022 → 2023 | 2023 → 2024 | 2024 → 2025 |
|---|---|---|---|
| Alunos na aba do ano | 860 | 1.014 | 1.156 |
| Com INDE no ano | 860 | 931 | 1.054 |
| Presentes no ano seguinte | 600 | 690 | 753 |
| Com pedra no ano seguinte | 570 | 678 | 753 |
| Fora da Casa Mágica no ano seguinte | 570 | 678 | 723 |
| Em Quartzo no ano seguinte | 52 (9,1%) | 74 (10,9%) | 100 (13,8%) |
| Uso | treino | treino | teste |

São 1.971 pares, com 226 casos de Quartzo (11,5%). Na aba de 2025, 1.031 alunos atendem às regras e
podem receber a previsão para 2026.

## 4. Momento da previsão

A previsão é feita depois que a PEDE do ano fecha e antes do começo do ano letivo seguinte. Nesse
momento já se conhecem os indicadores, as notas, a fase e a pedra do ano, e nada do ano seguinte.

A tabela `pares_alvo` separa as duas partes. As colunas até `_linha` são do ano de origem. As colunas
de `ano_destino` em diante são do ano seguinte, existem só para formar o alvo e conferir os pares, e
não podem entrar no modelo. As entradas do modelo ficam em uma tabela separada, sem nenhuma coluna do
ano seguinte. Ela está descrita em [features.md](features.md).

## 5. Validação

O teste imita o uso real: o modelo aprende com os anos passados e é avaliado em um ano que nunca viu.

| Divisão | Treina em | Avalia em | Para que serve |
|---|---|---|---|
| Temporal | pares que saem de 2022 | pares que saem de 2023 | escolher o modelo em uma situação parecida com a do uso real |
| Por aluno | quatro quintos dos alunos do treino | o quinto restante, em cinco rodadas | escolher o modelo usando todos os pares, sempre em alunos que ele não viu |
| Teste | pares que saem de 2022 e 2023 | pares que saem de 2024 | medir o modelo escolhido, uma vez, no quality gate |

A divisão por aluno é necessária porque 434 alunos têm dois pares no treino. Se os pares fossem
sorteados um a um, o modelo seria avaliado em alunos que já conhece, e o resultado pareceria melhor
do que é. Como o resultado depende um pouco do sorteio, faço a divisão cinco vezes e uso a média.

Nessa divisão, as métricas são calculadas dentro de cada ano de origem e depois vem a média dos dois.
Com os anos misturados, um modelo ganharia pontos só por reconhecer de que ano é cada aluno, porque a
taxa de Quartzo muda de um ano para outro. No uso real, a lista é sempre de um ano só.

No teste, 474 dos 723 alunos também estão no treino, com dados de anos anteriores. No uso real vai
ser assim, então eles continuam no teste. Vou informar em separado o desempenho nos outros 249, que
o modelo nunca viu.

As duas primeiras divisões estão em `src/validacao.py`, que recusa a tabela se encontrar nela algum
par de teste.

## 6. Métricas e custo dos erros

Os dois erros têm custos diferentes. Se um aluno que vai chegar a Quartzo fica fora da lista, ele
segue o ano sem atenção extra, e esse é o erro que mais quero evitar. Se um aluno que não chegaria a
Quartzo entra na lista, o custo é uma conversa a mais. Só que o tempo da equipe é limitado, e uma
lista grande demais deixa de ajudar a priorizar. Por isso fixo o tamanho da lista e meço quantos
casos ela pega.

| Métrica | O que responde | Papel |
|---|---|---|
| PR-AUC | a ordem de risco coloca os casos de Quartzo na frente? | comparar os modelos |
| Recall na lista | dos alunos que chegam a Quartzo, quantos estavam na lista de 20%? | critério de aprovação |
| Precisão na lista | dos alunos da lista, quantos chegam a Quartzo? | explicar o resultado para a equipe |
| Brier | a probabilidade informada é confiável? | critério de aprovação |

Não uso acurácia. No treino, dizer que ninguém vai chegar a Quartzo acerta 90% das vezes e não ajuda
nenhum aluno. A PR-AUC é mais indicada que a ROC-AUC aqui porque olha para os casos raros.

A referência é uma regra sem modelo: ordenar os alunos pelo INDE do ano, do menor para o maior. Nos
pares de treino ela tem PR-AUC de 0,36 (0,38 na média dos dois anos), e a lista com 20% dos alunos pega
61% dos casos, com precisão de 31%.

## 7. Critérios de aprovação

O modelo só vai para o Unity Catalog e para o endpoint se passar em todos os critérios, medidos uma
vez nos pares de teste.

| Critério | Limite | Por que esse limite |
|---|---|---|
| PR-AUC | maior que a da regra simples, no mesmo teste | se ordenar pelo INDE for tão bom quanto o modelo, não vale manter um modelo no ar |
| Recall na lista de 20% | pelo menos 50% | a lista precisa pegar no mínimo metade dos casos. A regra simples pega 61% no treino, e o limite deixa uma folga para a variação de um ano para outro |
| Recall na lista entre meninas e entre meninos | pelo menos 40% em cada grupo | a lista não pode funcionar só para um dos grupos. O limite é menor porque cada grupo tem cerca de metade dos casos, e a medida varia mais |
| Brier | menor que o de dar a todos a taxa de Quartzo do treino | a probabilidade precisa trazer informação sobre cada aluno |
| Contrato de entrada e saída | entrada inválida é recusada, e a resposta fica entre 0 e 1 | evita resposta sem sentido no app |

Os quatro primeiros limites ficam em `CRITERIOS`, em `src/config.py`. Se o modelo for reprovado, ele
não é promovido, e a regra simples continua sendo a melhor opção para montar a lista. O resultado está em
[quality_gate.md](quality_gate.md).

## 8. Limitações da base

- O modelo só aprende com quem fica no programa. Entre 26% e 30% dos alunos com INDE não aparecem no
  ano seguinte, e a saída é maior em Quartzo (56%). A previsão deve ser lida como a chance de Quartzo
  se o aluno continuar no programa.
- São poucos casos: 126 no treino e 100 no teste. As métricas têm uma margem de erro grande, e
  diferenças pequenas entre modelos podem ser acaso.
- A frequência de Quartzo muda de ano para ano (9,1%, 10,9% e 13,8% nos três pares), e alguns
  indicadores mudam de escala, como mostra a [análise exploratória](analise_exploratoria.md). Por isso o
  modelo compara cada aluno com a média do ano dele.
- A base é de uma única associação, em uma cidade. O modelo não deve ser levado para outro lugar sem
  ser treinado e avaliado de novo.
- As fases de 2025 seguem outra escala. O modelo recebe o atraso do aluno em anos, que vale para as
  duas escalas ([features.md](features.md)). Mesmo assim, a escala nova só aparece na previsão para
  2026, e ainda não há resultado que confirme o modelo nela.
- O modelo mostra associação entre indicadores e risco. Ele não diz a causa, nem se um reforço
  mudaria o resultado.
