import pandas as pd
import os
from ..caracteristicas.calendario import carregarVariaveisCalendario

def carregarDadosM1(caminhoPasta: str, configuracoesDados: dict) -> tuple:

    representacao = configuracoesDados.get('representacao', 'nivel')
    coluna_alvo = configuracoesDados.get('coluna_alvo', 'preco_milho_m')
    usar_exogenas = configuracoesDados.get('usar_exogenas', True)

    milhoNivel = pd.read_csv(os.path.join(caminhoPasta, "Milho1MBrasil.csv"))
    milhoNivel['data'] = pd.to_datetime(milhoNivel['data'])
    milhoNivel.set_index('data', inplace=True)
    seriePrecoOriginal = milhoNivel['preco_milho_m'].copy()

    if representacao == 'retorno':
        caminhoRetornos = configuracoesDados.get('caminho_retornos')
        if not caminhoRetornos or not os.path.exists(caminhoRetornos):
            raise FileNotFoundError(f"CSV de retornos nao encontrado: {caminhoRetornos}")

        milhoAlvo = pd.read_csv(caminhoRetornos)
        milhoAlvo['data'] = pd.to_datetime(milhoAlvo['data'])
        milhoAlvo.set_index('data', inplace=True)

        coluna_original = milhoAlvo.columns[0]
        milhoAlvo = milhoAlvo.rename(columns={coluna_original: coluna_alvo})
    else:
        milhoAlvo = milhoNivel.copy()

    dfConsolidado = milhoAlvo.copy()

    if usar_exogenas:
        dolar = pd.read_csv(os.path.join(caminhoPasta, "Dolar1M.csv"))
        cbot = pd.read_csv(os.path.join(caminhoPasta, "MilhoCBOT1M.csv"))
        for df in [dolar, cbot]:
            df['data'] = pd.to_datetime(df['data'])
            df.set_index('data', inplace=True)

        dfConsolidado = dfConsolidado.join(dolar, how='inner').join(cbot, how='inner')

    if configuracoesDados.get('usar_seno_cosseno_mes', True):
        caminhoCalendario = configuracoesDados.get('caminho_info_calendario')
        dfCalendario = carregarVariaveisCalendario(caminhoCalendario)
        dfConsolidado = dfConsolidado.join(dfCalendario, how='inner')

    dfConsolidado.sort_index(inplace=True)

    seriePrecoOriginal = seriePrecoOriginal.loc[seriePrecoOriginal.index.isin(dfConsolidado.index)]
    seriePrecoOriginal = seriePrecoOriginal.sort_index()

    return dfConsolidado, seriePrecoOriginal
