import numpy as np
import pandas as pd
import torch
from typing import Tuple

def criarJanelasT3(dfX: pd.DataFrame, serieY: pd.Series, janelaObservacao: int, horizonte: int = 3) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:

    if len(dfX) != len(serieY):
        raise ValueError("dfX e serieY devem ter o mesmo tamanho cronologico antes do janelamento.")

    X_lista = []
    y_lista = []
    datas_lista = []

    tamanhoTotal = len(dfX)
    indiceAlvoFinal = janelaObservacao + horizonte - 1

    for i in range(tamanhoTotal - indiceAlvoFinal):
        janela_X = dfX.iloc[i : i + janelaObservacao].values

        alvos = []
        datas = []
        for h in range(horizonte):
            idx = i + janelaObservacao + h
            alvos.append(serieY.iloc[idx])
            datas.append(serieY.index[idx])

        X_lista.append(janela_X)
        y_lista.append(alvos)
        datas_lista.append(datas)

    X_array = np.array(X_lista)
    y_array = np.array(y_lista)
    datas_array = np.array(datas_lista)

    return X_array, y_array, datas_array

def criarTensores(X: np.ndarray, y: np.ndarray, dispositivo: str = 'cpu') -> Tuple[torch.Tensor, torch.Tensor]:

    tensor_X = torch.tensor(X, dtype=torch.float32).to(dispositivo)
    tensor_y = torch.tensor(y, dtype=torch.float32).to(dispositivo)

    if tensor_y.dim() == 1:
        tensor_y = tensor_y.unsqueeze(1)

    return tensor_X, tensor_y
