from pathlib import Path
caminhoArquivo = Path(__file__).resolve()
RAIZPROJETO = caminhoArquivo.parents[2]

import pandas as pd
import numpy as np

milhoBrasil = pd.read_excel(RAIZPROJETO/'dados'/'brutos'/'Milho1DBrasilS2.xlsx')
milhoBrasil = milhoBrasil.iloc[3:, :2]
milhoBrasil = milhoBrasil.set_axis(range(len(milhoBrasil)), axis=0)

milhoBrasil.rename(columns={
    'INDICADOR DO MILHO ESALQ/BM&FBOVESPA':'data',
    'Unnamed: 1':'preco_milho_d'},
    inplace=True)

milhoBrasil['preco_milho_d'] = milhoBrasil['preco_milho_d'].astype(float)
milhoBrasil['data'] = pd.to_datetime(milhoBrasil['data'], format='%d/%m/%Y')

milhoBrasil.to_csv(RAIZPROJETO/'dados'/'processados'/'D1'/'Milho1DBrasil.csv', index=False)

dolar = pd.read_excel(RAIZPROJETO/'dados'/'brutos'/'dolar1DS.xlsx')
dolar = dolar.iloc[::-1]
dolar = dolar.iloc[1:]

dolar.rename(columns={
    'Data da série':'data',
    'DóLAR COMERCIAL ATUALIZADO àS 16H30':'preco_dolar_d'},
    inplace=True)

dolar['preco_dolar_d'] = dolar['preco_dolar_d'].astype(float)
dolar['data'] = pd.to_datetime(dolar['data'], format='%Y-%m-%d')

dolar = pd.merge(milhoBrasil, dolar, on='data', how='left')[['data', 'preco_dolar_d']]

print("Dias faltantes no dólar: ", dolar['preco_dolar_d'].isna().sum())
dolar.to_csv(RAIZPROJETO/'dados'/'processados'/'D1'/'Dolar1D.csv', index=False)

milhoCBOT1 = pd.read_csv(RAIZPROJETO/'dados'/'brutos'/'Milho1DForaS1.csv')
milhoCBOT1.rename(columns={'Data':'data', 'Último':'preco_milhoCbot_d'}, inplace=True)
milhoCBOT1 = milhoCBOT1.iloc[::-1]

milhoCBOT2 = pd.read_csv(RAIZPROJETO/'dados'/'brutos'/'Milho1DForaS2.csv')
milhoCBOT2.rename(columns={'Data':'data', 'Último':'preco_milhoCbot_d'}, inplace=True)
milhoCBOT2 = milhoCBOT2.iloc[2:]

milhoCBOT = pd.concat([milhoCBOT1, milhoCBOT2], axis=0)[['data', 'preco_milhoCbot_d']]
milhoCBOT['preco_milhoCbot_d'] = milhoCBOT['preco_milhoCbot_d'].map(lambda x: str(x).replace(',', '.')).astype(float)
milhoCBOT['data'] = pd.to_datetime(milhoCBOT['data'], format='%d.%m.%Y')

milhoCBOT = pd.merge(milhoBrasil, milhoCBOT, on='data', how='left')

print("Duplicados em Milho CBOT: \n", milhoCBOT[milhoCBOT['data'].duplicated()])
milhoCBOT = milhoCBOT.drop_duplicates()
milhoCBOT = milhoCBOT[['data', 'preco_milhoCbot_d']]

print("Dias faltantes em CBOT (antes de corrigir): ", milhoCBOT['preco_milhoCbot_d'].isna().sum())

milhoCBOT.loc[:, 'preco_milhoCbot_d'] = np.where(milhoCBOT['preco_milhoCbot_d'].isna(),
                                                 milhoCBOT['preco_milhoCbot_d'].shift(1),
                                                 milhoCBOT['preco_milhoCbot_d'])
milhoCBOT = milhoCBOT.set_axis(range(len(milhoCBOT)), axis=0)
print("Dias faltantes em CBOT (depois de corrigido): ", milhoCBOT['preco_milhoCbot_d'].isna().sum())
milhoCBOT.to_csv(RAIZPROJETO/'dados'/'processados'/'D1'/'MilhoCBOT1D.csv', index=False)
print("Limpeza finalizada com sucesso!")
