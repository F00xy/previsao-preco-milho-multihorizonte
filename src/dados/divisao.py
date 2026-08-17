import pandas as pd
from typing import Tuple

def dividirTreinoTeste(df: pd.DataFrame, fracao_teste: float = 0.15) -> Tuple[pd.DataFrame, pd.DataFrame]:

    tamanho_teste = max(1, round(len(df) * fracao_teste))

    if len(df) <= tamanho_teste:
        raise ValueError(f"Série tem {len(df)} meses, insuficiente para separar {tamanho_teste} para teste.")

    dfTreino = df.iloc[:-tamanho_teste].copy()
    dfTeste = df.iloc[-tamanho_teste:].copy()

    return dfTreino, dfTeste
