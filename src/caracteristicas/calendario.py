import pandas as pd
import os

def carregarVariaveisCalendario(caminho_csv: str) -> pd.DataFrame:

    if not os.path.exists(caminho_csv):
        raise FileNotFoundError(f"CSV de calendário não encontrado: {caminho_csv}")

    df = pd.read_csv(caminho_csv)
    df['data'] = pd.to_datetime(df['data'])
    df.set_index('data', inplace=True)

    return df[['mes_sin', 'mes_cos']]
