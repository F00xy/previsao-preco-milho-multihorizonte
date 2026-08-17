from pathlib import Path
caminhoArquivo = Path(__file__).resolve()
RAIZPROJETO = caminhoArquivo.parents[2]

import pandas as pd
import holidays

def calcularPascoa(ano):
    a = ano % 19
    b = ano // 100
    c = ano % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    mes = (h + l - 7 * m + 114) // 31
    dia = ((h + l - 7 * m + 114) % 31) + 1
    return pd.Timestamp(year=ano, month=mes, day=dia)

def calcularDiasSemNegociacao(inicio, fim):
    anos = range(inicio.year, fim.year + 1)
    diasExtras = []

    for ano in anos:
        diasExtras.append(pd.Timestamp(year=ano, month=12, day=24))
        diasExtras.append(pd.Timestamp(year=ano, month=12, day=31))

        dataPascoa = calcularPascoa(ano)
        segundaCarnaval = dataPascoa - pd.Timedelta(days=48)
        tercaCarnaval = dataPascoa - pd.Timedelta(days=47)
        diasExtras.extend([segundaCarnaval, tercaCarnaval])

    return pd.DatetimeIndex(diasExtras).normalize()

def identificarDiasFaltantes(df, colunaData):
    datas = pd.to_datetime(df[colunaData], errors="coerce").dropna().dt.normalize()

    anos = range(datas.min().year, datas.max().year + 1)
    feriados = list(holidays.BR(state="SP", years=anos).keys())

    feriados = feriados or []
    feriadosIdx = pd.to_datetime(pd.Series(feriados), errors="coerce").dropna().dt.normalize()

    diasUteis = pd.bdate_range(start=datas.min(), end=datas.max())
    if not feriadosIdx.empty:
        diasUteis = diasUteis.difference(feriadosIdx)

    diasSemNegociacao = calcularDiasSemNegociacao(datas.min(), datas.max())
    if not diasSemNegociacao.empty:
        diasUteis = diasUteis.difference(diasSemNegociacao)

    return diasUteis.difference(pd.DatetimeIndex(datas.unique()))

milhoBrasil = pd.read_csv(RAIZPROJETO/'dados'/'processados'/'D1'/'Milho1DBrasil.csv')
diasFaltantes = identificarDiasFaltantes(milhoBrasil, 'data')
print(f"Dias faltantes encontrados: {len(diasFaltantes)}")
print(diasFaltantes)
