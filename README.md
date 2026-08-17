# Previsão multi-passo do preço mensal do milho

Este repositório implementa um experimento de previsão do preço do milho no Brasil para três meses à frente (`t+1`, `t+2` e `t+3`). O protocolo compara LSTM, Transformer, ARIMAX, persistência e média móvel em quatro cenários formados pela combinação de:

- preço em nível ou retorno percentual;
- com ou sem variáveis exógenas de mercado (dólar comercial e milho CBOT).

As variáveis sazonais `mes_sin` e `mes_cos` são usadas em todos os cenários. Portanto, “sem exógenas” significa sem dólar e CBOT, e não ausência completa de variáveis auxiliares.

## Fluxo do experimento

O conjunto final contém 261 observações mensais de agosto de 2004 a abril de 2026; a série de retornos contém 260 observações por perder o primeiro mês no cálculo da variação percentual. O teste corresponde aos 15% finais da série. Os resultados salvos usam 37 origens de previsão, com alvos de fevereiro de 2023 a abril de 2026.

## Metodologia

### Cenários e modelos

O experimento executa quatro cenários:

| Cenário | Alvo | Variáveis de mercado | Modelos avaliados |
|---|---|---|---|
| `nivel_com_exogenas` | preço | dólar e CBOT | ARIMAX, LSTM, Transformer |
| `nivel_sem_exogenas` | preço | nenhuma | ARIMAX com calendário, persistência, média móvel, LSTM, Transformer |
| `retorno_com_exogenas` | retorno convertido novamente em preço | dólar e CBOT | ARIMAX, LSTM, Transformer |
| `retorno_sem_exogenas` | retorno convertido novamente em preço | nenhuma | ARIMAX com calendário, persistência, média móvel, LSTM, Transformer |

LSTM e Transformer produzem diretamente um vetor com três saídas. O ARIMAX opera em rolling origin: seus parâmetros são estimados uma vez no período de ajuste e o estado é atualizado com novas observações sem reajuste. Para previsões ARIMAX, as variáveis de calendário futuras são conhecidas e dólar/CBOT são persistidos a partir da origem.

### Divisão temporal e otimização

- Holdout de teste: 15% finais da série, sem embaralhamento.
- Validação final: 15% finais do conjunto de treino.
- Escalonamento: `StandardScaler` ajustado somente no período de ajuste de cada etapa.
- Otimização: TPE/Optuna com 50 tentativas por arquitetura e cenário.
- Backtesting da otimização: cinco folds expansíveis, cada um com seis meses de validação.
- Treino da otimização: até 100 épocas, com paciência 10.
- Treino final: até 200 épocas, com paciência 20.
- Semente padrão: 42.
- Função de perda neural: log-cosh ponderada em `20%`, `20%` e `60%` para `t+1`, `t+2` e `t+3`.
- Seleção no Optuna: MAE real ponderado nos folds, com maior peso para folds com mais observações de treino.

Com a configuração padrão, são aproximadamente 2.000 treinos neurais durante a otimização (`4 cenários × 2 arquiteturas × 50 trials × 5 folds`), além dos treinos finais. A execução completa pode levar bastante tempo, sobretudo sem GPU.

### Avaliação

São calculadas MAE, RMSE, MAPE, acurácia direcional (DA), R² e MedAE em três perspectivas:

- `igual`: média com pesos `1/3`, `1/3`, `1/3`;
- `ponderada`: pesos `0,2`, `0,2`, `0,6`;
- `t3`: somente o terceiro mês.

O Model Confidence Set (MCS), fornecido por `arch`, usa perdas absolutas, nível de significância de 10% e semente 42.

## Estrutura do projeto

```text
configuracoes/                 parâmetros de dados, treino, otimização e modelos
dados/
├── brutos/                    arquivos recebidos das fontes
└── processados/
    ├── D1/                    séries diárias limpas
    └── M1/                    séries mensais usadas pelo experimento
experimentos/                  métricas, previsões, gráficos, estudos e checkpoints
notebook/                      execução alternativa em notebook
scripts/
├── preparacao_dados/          limpeza, agregação mensal e calendário
├── exploracao_dados/          ACF e análise de dias faltantes
├── executarExperimentoCompleto.py
├── executarMcsComPrevisoesSalvas.py
└── executarAnaliseMcsConsolidada.py
src/
├── dados/                     carga, divisão, janelamento e escalonamento
├── caracteristicas/           variáveis cíclicas de calendário
├── modelos/                   LSTM e Transformer
├── baselines/                 persistência, média móvel e ARIMAX
├── treinamento/               loss, otimizadores e early stopping
├── otimizacao/                busca Optuna
├── avaliacao/                 backtesting, métricas, MCS e gráficos
├── uteis/                     configuração, logging, sementes e checkpoints
└── principal.py               orquestração dos quatro cenários
```

## Instalação

Na raiz do projeto:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Em Linux/macOS, a ativação equivalente é `source .venv/bin/activate`.

O `requirements.txt` já inclui `openpyxl`, usado na leitura dos arquivos brutos XLSX, e `holidays`, usado na análise de dias faltantes. Para executar o notebook, instale também Jupyter (`python -m pip install jupyterlab`).

## Dados

### Fontes e períodos

As fontes utilizadas são:

- preço brasileiro: [Indicador do Milho ESALQ/BM&FBovespa — CEPEA](https://cepea.org.br/br/indicador/milho.aspx), em R$/saca de 60 kg;
- dólar comercial: [Série do Dólar Comercial — CEPEA](https://cepea.org.br/br/serie-de-preco/dolar.aspx);
- milho internacional: [histórico do Milho Chicago/CBOT — Investing.com](https://br.investing.com/commodities/us-corn-historical-data).

Os períodos foram conferidos diretamente nos CSVs utilizados pelo projeto:

| Série | Arquivo processado | Período | Observações |
|---|---|---:|---:|
| Preço do milho no Brasil | `Milho1MBrasil.csv` | 2004-08-01 a 2026-04-01 | 261 |
| Dólar comercial | `Dolar1M.csv` | 2004-08-01 a 2026-04-01 | 261 |
| Milho CBOT | `MilhoCBOT1M.csv` | 2004-08-01 a 2026-04-01 | 261 |
| Retorno do milho no Brasil | `MilhoPCT1MBrasil.csv` | 2004-09-01 a 2026-04-01 | 260 |

Antes do alinhamento, os dois CSVs brutos da CBOT cobrem conjuntamente o período de 2004-07-01 a 2026-05-01. As séries diárias processadas são alinhadas ao calendário do preço brasileiro e cobrem 2004-08-02 a 2026-04-28, com 5.413 observações sem valores ausentes.


### Disponibilização dos dados

Por questões de direitos de uso e redistribuição, a versão pública do projeto fornece apenas os links das fontes e os scripts necessários para transformar os arquivos. Os dados brutos e processados não devem ser redistribuídos junto com o código.

Para reproduzir o conjunto usado no experimento:

1. acesse as três fontes indicadas acima;
2. baixe as séries para os mesmos intervalos informados;
3. salve os arquivos brutos em `dados/brutos/` com os nomes esperados;
4. execute os scripts da seção [Preparação dos dados](#preparação-dos-dados), na ordem apresentada.

Essa opção preserva os direitos dos provedores e permite que cada usuário obtenha os dados diretamente das fontes responsáveis.

### Arquivos brutos esperados

Coloque os downloads em `dados/brutos/` com estes nomes:

```text
Milho1DBrasilS2.xlsx
Dolar1DS.xlsx
Milho1DForaS1.csv
Milho1DForaS2.csv
```

## Preparação dos dados

Execute os comandos na ordem abaixo, a partir da raiz:

```powershell
python scripts/preparacao_dados/limparSerie.py
python scripts/preparacao_dados/converterSeriesMensal.py
python scripts/preparacao_dados/gerarVariaveisCalendario.py
python scripts/exploracao_dados/analiseAcf.py
```

O último script faz a análise gráfica de autocorrelação e também gera `dados/processados/M1/MilhoPCT1MBrasil.csv`. Como usa `plt.show()`, pode ser necessário fechar as janelas dos gráficos para o processo terminar. Os diretórios `dados/processados/D1` e `dados/processados/M1` precisam existir.

Opcionalmente, verifique dias úteis ausentes com:

```powershell
python scripts/exploracao_dados/analiseDiasFaltantes.py
```

## Execução

### Experimento completo

```powershell
python scripts/executarExperimentoCompleto.py
```

O script carrega os YAMLs de `configuracoes/`, fixa a semente, executa os quatro cenários e grava o log em `experimentos/logs/experimento.log`.

### Recalcular o MCS sem treinar novamente

O caminho recomendado usa o CSV consolidado, preservando as datas das previsões:

```powershell
python scripts/executarMcsComPrevisoesSalvas.py `
  --arquivo experimentos/previsoes_modelos.csv `
  --alpha 0.1 `
  --semente 42
```

Também existe uma análise que percorre os arquivos de cada cenário:

```powershell
python scripts/executarAnaliseMcsConsolidada.py
```

## Saídas

Cada pasta em `experimentos/<cenario>/` contém:

- `metricas/`: tabelas por perspectiva, estacionariedade e históricos de treino;
- `previsoes/`: previsões completas e valores reais;
- `figuras/`: curvas de aprendizado, previsão versus real e diagnósticos de resíduos;
- `otimizacao/`: melhores parâmetros, trials e objeto Optuna;
- `checkpoints/`: pesos, arquitetura, escalonador, ordem das features, cortes temporais e versões do ambiente.

Na raiz de `experimentos/` ficam as tabelas consolidadas e os resultados globais do MCS.

## Resultados atuais

Os resultados abaixo correspondem ao snapshot de dados e aos artefatos atualmente presentes no repositório. A análise se concentra nos três MAEs e nos testes estatísticos. A tabela apresenta os cinco melhores pares pelo MAE 20-20-60 e acrescenta a LSTM em nível com exógenas por ter sido selecionada pelo MCS em `t+3`:

| Cenário | Modelo | MAE igual | MAE 20-20-60 | MAE t+3 | RMSE t+3 | MCS t+3 |
|---|---:|---:|---:|---:|---:|---:|
| `retorno_com_exogenas` | LSTM | **4,458** | **4,945** | **5,675** | 8,387 | incluído |
| `retorno_sem_exogenas` | ARIMAX calendário | 5,074 | 5,758 | 6,784 | 9,822 | excluído |
| `retorno_sem_exogenas` | LSTM | 5,265 | 6,044 | 7,213 | 9,400 | excluído |
| `nivel_sem_exogenas` | ARIMAX calendário | 5,503 | 6,267 | 7,414 | 10,517 | excluído |
| `retorno_sem_exogenas` | Transformer | 5,398 | 6,331 | 7,732 | 9,844 | excluído |
| `nivel_com_exogenas` | LSTM | 15,543 | 12,138 | 7,031 | 9,557 | incluído |

As tabelas completas estão em:

- [`experimentos/resultados_consolidados_igual.csv`](experimentos/resultados_consolidados_igual.csv)
- [`experimentos/resultados_consolidados_ponderada.csv`](experimentos/resultados_consolidados_ponderada.csv)
- [`experimentos/resultados_consolidados_t3.csv`](experimentos/resultados_consolidados_t3.csv)

### Leitura dos resultados

- A LSTM treinada sobre retornos com dólar e CBOT foi a melhor em todas as perspectivas de MAE. Em relação ao segundo colocado, reduziu o MAE em 12,1% na média igual, 14,1% na ponderação 20-20-60 e 16,3% em `t+3`.
- O ARIMAX com calendário e alvo em retornos ficou em segundo lugar, mostrando que um modelo estatístico mais simples permaneceu bastante competitivo.
- As exógenas não ajudaram de forma uniforme: melhoraram claramente a LSTM em retornos, mas pioraram o Transformer em retornos. Assim, os resultados não sustentam a afirmação geral de que adicionar dólar e CBOT sempre melhora a previsão.
- O Transformer não superou LSTM nem ARIMAX neste conjunto pequeno. Sua maior capacidade pode estar sendo penalizada pela quantidade limitada de observações mensais.

### Testes de estacionariedade

ADF e KPSS usam hipóteses nulas opostas: no ADF, a hipótese nula indica raiz unitária; no KPSS, indica estacionariedade. Ao nível de 5%, os resultados do período de treino são:

| Série | p-valor ADF | Conclusão ADF | p-valor KPSS | Conclusão KPSS |
|---|---:|---|---:|---|
| Preço do milho em nível | 0,9187 | não estacionária | 0,0100 | não estacionária |
| Retorno do milho | 2,24 × 10⁻¹⁵ | estacionária | 0,1000 | estacionária |
| Dólar comercial | 0,9659 | não estacionária | 0,0100 | não estacionária |
| Milho CBOT | 0,2189 | não estacionária | 0,1000 | estacionária |

Os dois testes concordam que o preço do milho em nível não é estacionário e que sua representação em retornos é estacionária. Para o milho CBOT, ADF e KPSS divergem; portanto, não há evidência conjunta suficiente para classificá-lo de forma conclusiva.

### Model Confidence Set

Com `alpha=0,10`, os modelos incluídos foram:

| Perspectiva | Modelos no conjunto de confiança |
|---|---|
| Igual | `retorno_com_exogenas_LSTM` |
| 20-20-60 | `retorno_com_exogenas_LSTM` |
| t+3 | `retorno_com_exogenas_LSTM`, `nivel_com_exogenas_LSTM` |

Em `t+3`, ocorre uma diferença importante entre o ranking das métricas agregadas e o teste estatístico:

| Cenário e modelo | MAE t+3 | RMSE t+3 | p-valor MCS | Resultado MCS |
|---|---:|---:|---:|---|
| `retorno_sem_exogenas` — ARIMAX calendário | **6,7839** | 9,8219 | 0,007 | excluído |
| `nivel_com_exogenas` — LSTM | 7,0314 | **9,5566** | 0,331 | incluído |

O ARIMAX calendário tem MAE menor, enquanto a LSTM em nível com exógenas tem RMSE menor. O MCS deste projeto é calculado com a sequência de perdas absolutas; o RMSE não entra no teste. A decisão considera a variabilidade, a dependência temporal e as diferenças relativas entre todos os modelos por meio de eliminação com bootstrap, não apenas a ordem do MAE agregado. Por isso, um modelo com MAE ligeiramente pior pode permanecer no conjunto de confiança enquanto outro é excluído. O resultado deve ser interpretado com cautela, pois há somente 37 origens de previsão no teste, uma única semente e um único holdout temporal.

## Reprodutibilidade

Os checkpoints neurais armazenam pesos, arquitetura, escalonador, ordem das features, representação do alvo, janela, horizonte, cortes temporais, semente e versões de Python, PyTorch, NumPy e scikit-learn. Isso facilita reabrir um modelo treinado, mas a reprodução integral ainda depende de preservar o snapshot exato dos dados e o ambiente definido em `requirements.txt`.
