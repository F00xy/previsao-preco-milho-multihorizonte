import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller, kpss

def testarAdf(serie: np.ndarray, nome: str = '') -> dict:

    serie_np = np.array(serie).astype(float)
    resultado = adfuller(serie_np, autolag='AIC')

    return {
        'nome': nome,
        'test_statistic': resultado[0],
        'p_value': resultado[1],
        'lags_usados': resultado[2],
        'n_obs': resultado[3],
        'critical_values': resultado[4],
        'is_stationary': resultado[1] < 0.05,
    }

def testarKpss(serie: np.ndarray, nome: str = '') -> dict:

    serie_np = np.array(serie).astype(float)

    estatistica, p_valor, n_lags, valores_criticos = kpss(serie_np, regression='c', nlags='auto')

    return {
        'nome': nome,
        'test_statistic': estatistica,
        'p_value': p_valor,
        'lags_usados': n_lags,
        'critical_values': valores_criticos,
        'is_stationary': p_valor >= 0.05,
    }

def relatorioEstacionariedade(df: pd.DataFrame, colunas: list) -> pd.DataFrame:

    registros = []

    for col in colunas:
        if col not in df.columns:
            raise KeyError(f"Coluna '{col}' não encontrada no DataFrame.")

        serie = df[col].dropna().values

        res_adf = testarAdf(serie, nome=col)
        res_kpss = testarKpss(serie, nome=col)

        registros.append({
            'coluna': col,
            'adf_statistic': res_adf['test_statistic'],
            'adf_pvalue': res_adf['p_value'],
            'adf_estacionaria': res_adf['is_stationary'],
            'kpss_statistic': res_kpss['test_statistic'],
            'kpss_pvalue': res_kpss['p_value'],
            'kpss_estacionaria': res_kpss['is_stationary'],
        })

    return pd.DataFrame(registros)
