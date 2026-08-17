import pandas as pd
import os

def carregarRetornos(caminho_csv: str) -> pd.DataFrame:

    if not os.path.exists(caminho_csv):
        raise FileNotFoundError(f"CSV de retornos não encontrado: {caminho_csv}")

    df = pd.read_csv(caminho_csv)
    df['data'] = pd.to_datetime(df['data'])
    df.set_index('data', inplace=True)

    return df

def preProcessarSerie(df: pd.DataFrame, representacao: str, configuracoesDados: dict) -> pd.DataFrame:

    if representacao == 'retorno':
        caminhoRetornos = configuracoesDados.get('caminho_retornos')
        if caminhoRetornos:
            dfRetornos = carregarRetornos(caminhoRetornos)
            colunaAlvo = configuracoesDados.get('coluna_alvo', 'preco_milho_m')
            colunaRetorno = dfRetornos.columns[0]

            dfResult = df.copy()

            datasComuns = dfResult.index.intersection(dfRetornos.index)
            dfResult = dfResult.loc[datasComuns]
            dfResult[colunaAlvo] = dfRetornos.loc[datasComuns, colunaRetorno].values

            return dfResult
        else:
            raise ValueError("Caminho do CSV de retornos não configurado em dados.yaml")

    return df.copy()
