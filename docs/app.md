# App de consumo

O app `risco-quartzo-app` é a forma de a equipe pedagógica usar o modelo sem escrever código. Ele roda no
Databricks Apps, consulta o endpoint `risco-quartzo` e explica a resposta: a chance, a faixa de risco e o
que mais pesou. O código está na pasta `app/`.

## 1. Onde roda e quem acessa

| Campo | Valor |
|---|---|
| App | `risco-quartzo-app`, no Databricks Apps da Free Edition |
| Tela | Streamlit, com três abas: um aluno, lista de acompanhamento e sobre o modelo |
| Modelo | endpoint `risco-quartzo`, que serve a versão 1 de `workspace.passos_magicos.risco_quartzo` |
| Identidade do app | um service principal criado com o app, com permissão só de consulta no endpoint |
| Quem abre | quem tem acesso ao workspace e permissão no app, depois do login da Databricks |

Na primeira vez, a Databricks pede a cada pessoa que autorize o app a confirmar quem ela é. O app não usa o
acesso da pessoa para chamar o modelo. Ele chama o endpoint com a própria identidade, que o
`databricks.yml` declara como recurso com permissão `CAN_QUERY`. Assim, nenhum token fica no código, e o app
não consegue mudar o endpoint nem ler as tabelas.

## 2. Um aluno

A pessoa preenche os seis campos do contrato: ano da PEDE, idade, fase, IDA, IEG e IPV. O formulário já
limita cada campo à faixa aceita pelo modelo. O que só se confere com o conjunto, como a idade que não
combina com a fase, fica com o modelo, que recusa e diz o motivo.

Para o segundo aluno inventado do [deploy.md](deploy.md) (14 anos na fase 4 em 2025, com IDA 4,0, IEG 7,0 e
IPV 6,0), o app mostra:

- "54,1% de chance, risco alto", para 2026, com os cortes das faixas;
- "O que mais aumentou a chance: atraso escolar (+29,7 pontos) e IPV (+26,0 pontos).";
- um gráfico com a contribuição de cada indicador, em pontos percentuais, com o que aumenta a chance em
  laranja e o que reduz em azul;
- o que aconteceu no teste com os alunos da mesma faixa: 46% dos alunos de 2024 com risco alto chegaram a
  Quartzo em 2025, com intervalo de 95% de 38% a 54%;
- o aviso de que a chance tende a sair baixa, e por isso vale mais a faixa e a ordem do que o número;
- o pedido e a resposta do endpoint, para quem quiser ver a chamada.

Com 25 anos na fase 1, o app mostra "O modelo recusou a entrada: idade e fase não combinam." e não mostra
chance nenhuma.

## 3. Lista de acompanhamento

A pessoa manda um CSV com uma linha por aluno e as colunas `ano`, `idade`, `fase`, `ida`, `ieg` e `ipv`. O
app aceita vírgula ou ponto e vírgula entre as colunas e, com ponto e vírgula, vírgula decimal, que é o
formato do Excel em português. Há um botão para baixar uma planilha de exemplo com três alunos inventados.

- Outras colunas, como um código do aluno, aparecem no resultado, mas não vão para o modelo.
- Todos os alunos vão ao endpoint num pedido só, com no máximo 5.000 por planilha.
- O resultado vem do maior para o menor risco. A lista de acompanhamento marca os 20% de maior chance de cada
  ano, com a mesma regra usada no treino e no quality gate.
- Cada aluno mostra o indicador que mais aumentou a chance dele.
- O resultado pode ser baixado em CSV.

Se alguma linha estiver fora do contrato, o modelo recusa a planilha inteira, e o app mostra o motivo de cada
linha, contando a partir do primeiro aluno. Um texto no lugar de um número, por exemplo, volta como "linha 2:
ida está vazio ou não é um número".

## 4. Sobre o modelo

A terceira aba resume o que a equipe precisa saber antes de usar a chance:

- o modelo usa o IDA, o IEG e o IPV, comparados com a média do ano, e o atraso escolar;
- no teste, a lista de 20% pegou 67 dos 100 casos, e ordenar pelo INDE pegou 64. O modelo empatou com a regra
  simples; o que ele acrescenta é a chance e o que mais pesou;
- a lista pegou menos casos entre as meninas (55%) do que entre os meninos (77%);
- o modelo só avalia alunos de 2022 a 2025;
- a parte de cada faixa que chegou a Quartzo no teste;
- a versão que o endpoint serve, lida do próprio endpoint.

## 5. Erros

| O que deu errado | O que o app mostra |
|---|---|
| Entrada fora do contrato | o motivo que o modelo devolveu, linha por linha |
| Coluna faltando na planilha | quais colunas faltam, antes de chamar o modelo |
| Planilha vazia ou com mais de 5.000 alunos | o que corrigir, antes de chamar o modelo |
| App sem permissão no endpoint | que é preciso conferir o recurso do endpoint nas configurações do app |
| Endpoint inexistente | que ele é criado pelo job `publicacao` |
| Endpoint demorando, por exemplo ao ligar | que ele pode estar ligando e que vale tentar de novo |

Enquanto espera, o app avisa que a primeira resposta leva cerca de 30 segundos se o endpoint estiver
desligado.

## 6. Uso responsável

O topo do app diz para que a chance serve e para que não serve: ela ajuda a decidir com quem a equipe
conversa primeiro, não diz a causa de uma queda e não deve ser usada para negar vaga ou bolsa, tirar aluno do
programa ou avaliar professor. São os mesmos limites da descrição do modelo no Unity Catalog.

O app não guarda nada. A planilha fica só na memória da sessão da pessoa, e só os seis campos vão ao modelo.

## 7. Como rodar

Com a CLI logada, na raiz do repositório:

```bash
databricks bundle deploy
databricks bundle run app_consumo
```

O `deploy` cria o app e a identidade dele. O `run` envia o código da pasta `app/` e liga o app. Na Free
Edition, o app para sozinho em até 24 horas depois de ligado; para ligar de novo, basta repetir o `run`. O endereço
aparece no fim do comando e na página do app na Databricks.

O Databricks Apps roda o app com Python 3.11, Streamlit 1.38 e o SDK da Databricks 0.33, que já vêm
instalados. O `app/requirements.txt` só registra essas versões.

## 8. Testes

O app só leva a pasta `app/`. Por isso ele repete algumas regras de `src/`: os campos do contrato, as
faixas, a regra da lista e o formato do pedido. O `tests/test_app.py` confere que elas continuam iguais às
de `src/` e que os números da aba "Sobre o modelo" são os do [quality_gate.md](quality_gate.md).

Os testes também rodam a tela no Streamlit, com uma API falsa no lugar da Databricks: uma previsão explicada,
uma recusa com o motivo e a tabela da lista. O envio do arquivo não roda nesse tipo de teste; a leitura da
planilha é testada direto, com os dois formatos de CSV e as planilhas com problema.

## 9. Limitações

- Na Free Edition, o app para em até 24 horas depois de ligado e precisa ser ligado de novo. Em 16/12/2026, a
  plataforma o desligou antes do prazo, com a mensagem "App compute was stopped due to workspace or account status".
- A primeira consulta depois de 30 minutos sem uso espera o endpoint ligar, uns 26 segundos.
- O app não guarda as previsões. O registro das consultas e o monitoramento ficam para o passo 9.
- A lista é montada com os alunos da planilha. Uma planilha só com parte da turma gera uma lista de 20% dessa
  parte.
