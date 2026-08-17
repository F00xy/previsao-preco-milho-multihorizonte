import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

def converterRetornoParaPreco(retornos: np.ndarray, datas_alvo: np.ndarray,
                               seriePrecoOriginal: pd.Series) -> np.ndarray:

    n_amostras = retornos.shape[0]
    horizonte = retornos.shape[1]
    precos = np.full_like(retornos, np.nan, dtype=float)

    for i in range(n_amostras):

        data_t1 = datas_alvo[i, 0]
        precos_antes = seriePrecoOriginal[seriePrecoOriginal.index < pd.Timestamp(data_t1)]
        if len(precos_antes) == 0:
            continue

        p_t = precos_antes.iloc[-1]

        p_anterior = p_t
        for h in range(horizonte):
            p_anterior = p_anterior * (1.0 + retornos[i, h])
            precos[i, h] = p_anterior

    return precos

def obterPrecosOrigem(datas_alvo: np.ndarray,
                      seriePrecoOriginal: pd.Series) -> np.ndarray:

    datas_alvo_np = np.asarray(datas_alvo)
    if datas_alvo_np.ndim != 2 or datas_alvo_np.shape[1] == 0:
        raise ValueError("datas_alvo deve ter shape (amostras, horizonte).")

    serie_preco = seriePrecoOriginal.copy()
    serie_preco.index = pd.to_datetime(serie_preco.index)
    serie_preco = serie_preco.sort_index()

    precos_origem = np.empty(datas_alvo_np.shape[0], dtype=float)
    for i, data_t1 in enumerate(datas_alvo_np[:, 0]):
        posicao_origem = serie_preco.index.searchsorted(
            pd.Timestamp(data_t1), side='left'
        ) - 1
        if posicao_origem < 0:
            raise ValueError(
                f"Nao existe preco conhecido anterior ao alvo {pd.Timestamp(data_t1)}."
            )
        precos_origem[i] = float(serie_preco.iloc[posicao_origem])

    return precos_origem

def calcularMetricasMultiPasso(alvos: np.ndarray, preds: np.ndarray,
                               precos_origem: np.ndarray) -> dict:

    alvos = np.asarray(alvos)
    preds = np.asarray(preds)
    precos_origem = np.asarray(precos_origem).reshape(-1)

    if alvos.shape != preds.shape or alvos.ndim != 2 or alvos.shape[1] != 3:
        raise ValueError("alvos e preds devem ter shape (amostras, 3).")
    if len(precos_origem) != len(alvos):
        raise ValueError("Deve existir um preco de origem para cada amostra.")

    pesos = [1/3, 1/3, 1/3]
    pesos_treinamento = [0.2, 0.2, 0.6]

    metricas_por_passo = []
    for h in range(3):
        met = calcularTodasMetricas(
            alvos[:, h], preds[:, h], precos_origem
        )
        metricas_por_passo.append(met)

    chaves = metricas_por_passo[0].keys()
    met_igual = {}
    for k in chaves:
        met_igual[k] = sum(pesos[h] * metricas_por_passo[h][k] for h in range(3))

    met_ponderada = {}
    for k in chaves:
        met_ponderada[k] = sum(pesos_treinamento[h] * metricas_por_passo[h][k] for h in range(3))

    met_t3 = metricas_por_passo[2]

    return {
        'por_passo': metricas_por_passo,
        'igual': met_igual,
        'ponderada': met_ponderada,
        't3': met_t3
    }

def calcularMape(y_true: np.ndarray, y_pred: np.ndarray) -> float:

    y_true_np = np.array(y_true)
    y_pred_np = np.array(y_pred)

    mascara = y_true_np != 0
    if np.sum(mascara) == 0:
        return 0.0

    return np.mean(np.abs((y_true_np[mascara] - y_pred_np[mascara]) / y_true_np[mascara])) * 100

def calcularDa(y_true: np.ndarray, y_pred: np.ndarray,
               precos_origem: np.ndarray) -> float:

    y_true_np = np.asarray(y_true).reshape(-1)
    y_pred_np = np.asarray(y_pred).reshape(-1)
    precos_origem_np = np.asarray(precos_origem).reshape(-1)

    if not (
        len(y_true_np) == len(y_pred_np) == len(precos_origem_np)
    ):
        raise ValueError(
            "y_true, y_pred e precos_origem devem ter o mesmo tamanho."
        )
    if len(y_true_np) == 0:
        raise ValueError("A Directional Accuracy requer ao menos uma amostra.")

    direcao_real = np.sign(y_true_np - precos_origem_np)
    direcao_pred = np.sign(y_pred_np - precos_origem_np)

    return float(np.mean(direcao_real == direcao_pred) * 100)

def calcularR2(y_true: np.ndarray, y_pred: np.ndarray) -> float:

    y_true_np = np.array(y_true)
    y_pred_np = np.array(y_pred)

    ss_res = np.sum((y_true_np - y_pred_np) ** 2)
    ss_tot = np.sum((y_true_np - np.mean(y_true_np)) ** 2)

    if ss_tot == 0:
        return 0.0

    return float(1.0 - ss_res / ss_tot)

def calcularMedae(y_true: np.ndarray, y_pred: np.ndarray) -> float:

    y_true_np = np.array(y_true)
    y_pred_np = np.array(y_pred)

    return float(np.median(np.abs(y_true_np - y_pred_np)))

def calcularTodasMetricas(y_true: np.ndarray, y_pred: np.ndarray,
                          precos_origem: np.ndarray) -> dict:

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = calcularMape(y_true, y_pred)
    da = calcularDa(y_true, y_pred, precos_origem)
    r2 = calcularR2(y_true, y_pred)
    medae = calcularMedae(y_true, y_pred)

    resultado = {
        'mae': mae,
        'rmse': rmse,
        'mape': mape,
        'da': da,
        'r2': r2,
        'medae': medae,
    }

    return resultado
