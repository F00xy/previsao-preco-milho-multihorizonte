from pathlib import Path
caminhoArquivo = Path(__file__).resolve()
RAIZPROJETO = caminhoArquivo.parents[2]

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

def calcularAcf(serie, h):
    media = np.mean(serie)
    amostraShiftH = serie.shift(h)
    acf = np.mean((serie - media)*(amostraShiftH - media))
    return acf

def conjuntoAcf(serie, nIntervalos):
    acf0 = calcularAcf(serie, 0)
    coletarAcf = []

    for i in range(1, nIntervalos):
        acfUnico = calcularAcf(serie, i)
        coletarAcf.append(acfUnico/acf0)
    return coletarAcf

milhoBrasil = pd.read_csv(RAIZPROJETO /'dados'/'processados'/'M1'/'Milho1MBrasil.csv')
milhoTreinoBrasil = milhoBrasil.loc[:int(len(milhoBrasil)*0.70)].copy()

milhoTreinoBrasil['data'] = pd.to_datetime(milhoTreinoBrasil['data'], format='%Y-%m-%d')

plt.figure(figsize=(10, 4))
plt.plot(milhoTreinoBrasil['data'], milhoTreinoBrasil['preco_milho_m'])
plt.xlabel('Data')
plt.ylabel('Preço')
plt.title('Preço do Milho - Conjunto de Treino (70%)')
plt.xticks(
    ticks=milhoTreinoBrasil['data'][::max(1, len(milhoTreinoBrasil)//12)],
    labels=milhoTreinoBrasil['data'].dt.strftime('%m/%Y')[::max(1, len(milhoTreinoBrasil)//12)],
    rotation=45
)
plt.tight_layout()
plt.show()

milhoAcf = conjuntoAcf(milhoTreinoBrasil['preco_milho_m'], 20)
lags = list(range(1, 20))
plt.figure(figsize=(8, 4))
plt.bar(lags, milhoAcf)
plt.xlabel('Lag')
plt.ylabel('ACF')
plt.title('Correlograma (ACF) do Preço do Milho')
plt.xticks(lags)
limite = 2/np.sqrt(len(milhoTreinoBrasil['preco_milho_m']))
plt.axhline(y=limite, color='r', linestyle='dotted')
plt.tight_layout()
plt.show()

milhoDiferencaPCT = pd.DataFrame(milhoBrasil['data'], columns=['data'])
milhoDiferencaPCT['data'] = pd.to_datetime(milhoDiferencaPCT['data'], format='%Y-%m-%d')

milhoDiferencaPCT['preco_milho_m'] = milhoBrasil['preco_milho_m'].pct_change()
milhoDiferencaPCT = milhoDiferencaPCT.dropna()

milhoTreinoDiferencaPCT = milhoDiferencaPCT.loc[:int(len(milhoDiferencaPCT)*0.70)].copy()

plt.figure(figsize=(10, 4))
plt.plot(milhoTreinoDiferencaPCT['data'], milhoTreinoDiferencaPCT['preco_milho_m'])
plt.xlabel('Data')
plt.ylabel('Retorno Percentual')
plt.title('Retorno do Milho - Conjunto de Treino (70%)')
plt.xticks(
    ticks=milhoTreinoDiferencaPCT['data'][::max(1, len(milhoTreinoDiferencaPCT)//12)],
    labels=milhoTreinoDiferencaPCT['data'].dt.strftime('%m/%Y')[::max(1, len(milhoTreinoDiferencaPCT)//12)],
    rotation=45
)
plt.tight_layout()
plt.show()

retornoAcf = conjuntoAcf(milhoTreinoDiferencaPCT['preco_milho_m'], 20)
plt.figure(figsize=(8, 4))
plt.bar(lags, retornoAcf)
plt.xlabel('Lag')
plt.ylabel('ACF')
plt.title('Correlograma (ACF) dos Retornos do Milho')
plt.xticks(lags)
limite_ret = 2/np.sqrt(len(milhoTreinoDiferencaPCT['preco_milho_m']))
plt.axhline(y=limite_ret, color='r', linestyle='dotted')
plt.axhline(y=-limite_ret, color='r', linestyle='dotted')
plt.tight_layout()
plt.show()

milhoDiferencaPCT.rename(columns={'preco_milho_m':'preco_milhoPCT_m'}, inplace=True)
milhoDiferencaPCT.to_csv(RAIZPROJETO /'dados'/'processados'/'M1'/'MilhoPCT1MBrasil.csv', index=False)
