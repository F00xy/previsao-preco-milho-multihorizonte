from pathlib import Path
caminhoArquivo = Path(__file__).resolve()
RAIZPROJETO = caminhoArquivo.parents[2]

import pandas as pd

def paraMensal(df, coluna_data="data", diaMes=1):
    df = df.copy()
    df = df.set_index(coluna_data)

    mensal = df.resample("ME").first()
    if diaMes is not None:
        diaMes = int(diaMes)
        if diaMes < 1 or diaMes > 28:
            raise ValueError("diaMes deve estar entre 1 e 28")

        def ajustar_dia(data):
            ultimo_dia = (data + pd.offsets.MonthEnd(0)).day
            dia = diaMes if diaMes <= ultimo_dia else ultimo_dia
            return data.replace(day=dia)

        mensal.index = mensal.index.map(ajustar_dia)

    return mensal.reset_index()

milhoBrasil = pd.read_csv(RAIZPROJETO/'dados'/'processados'/'D1'/'Milho1DBrasil.csv')
milhoBrasil['data'] = pd.to_datetime(milhoBrasil['data'], format='%Y-%m-%d')

dolar = pd.read_csv(RAIZPROJETO/'dados'/'processados'/'D1'/'Dolar1D.csv')
dolar['data'] = pd.to_datetime(dolar['data'], format='%Y-%m-%d')

milhoCBOT = pd.read_csv(RAIZPROJETO/'dados'/'processados'/'D1'/'milhoCBOT1D.csv')
milhoCBOT['data'] = pd.to_datetime(milhoCBOT['data'], format='%Y-%m-%d')

milhoBrasilMensal = paraMensal(milhoBrasil)
dolarMensal = paraMensal(dolar)
milhoCBOTMensal = paraMensal(milhoCBOT)

milhoBrasilMensal.rename(columns={'preco_milho_d': 'preco_milho_m'}, inplace=True)
dolarMensal.rename(columns={'preco_dolar_d': 'preco_dolar_m'}, inplace=True)
milhoCBOTMensal.rename(columns={'preco_milhoCBOT_d': 'preco_milhoCBOT_m'}, inplace=True)

milhoBrasilMensal.to_csv(RAIZPROJETO/'dados'/'processados'/'M1'/'Milho1MBrasil.csv', index=False)
dolarMensal.to_csv(RAIZPROJETO/'dados'/'processados'/'M1'/'Dolar1M.csv', index=False)
milhoCBOTMensal.to_csv(RAIZPROJETO/'dados'/'processados'/'M1'/'milhoCBOT1M.csv', index=False)
