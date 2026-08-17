import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from .paradaAntecipada import ParadaAntecipada
import numpy as np
import logging

PESOS_HORIZONTE = [0.2, 0.2, 0.6]

def _criarOtimizador(modelo: nn.Module, nome: str, lr: float) -> torch.optim.Optimizer:

    if nome == 'AdamW':
        return torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=0.01)
    elif nome == 'Adam':
        return torch.optim.Adam(modelo.parameters(), lr=lr)
    elif nome == 'SGD':
        return torch.optim.SGD(modelo.parameters(), lr=lr, momentum=0.9)
    else:
        raise ValueError(f"Otimizador '{nome}' não suportado. Use: AdamW, Adam, SGD.")

def _calcularMaePonderado(previsoes: torch.Tensor, alvos: torch.Tensor,
                           pesos: torch.Tensor) -> torch.Tensor:

    erros = torch.abs(previsoes - alvos)
    erros_ponderados = erros * pesos
    return erros_ponderados.sum(dim=1).mean()

def _calcularPerdaPonderada(previsoes: torch.Tensor, alvos: torch.Tensor,
                             pesos: torch.Tensor) -> torch.Tensor:

    diferenca = previsoes - alvos

    erros = torch.abs(diferenca) + torch.nn.functional.softplus(-2.0 * torch.abs(diferenca)) - np.log(2.0)
    erros_ponderados = erros * pesos
    return erros_ponderados.sum(dim=1).mean()

def treinarModelo(modelo: nn.Module, X_treino: torch.Tensor, y_treino: torch.Tensor,
                  X_val: torch.Tensor, y_val: torch.Tensor,
                  epocas: int, batch_size: int, lr: float, paciencia: int,
                  dispositivo: str = 'cpu', semente: int = 42,
                  nome_otimizador: str = 'AdamW',
                  mostrar_epocas: bool = False) -> tuple:

    g = torch.Generator()
    g.manual_seed(semente)

    treino_loader = DataLoader(TensorDataset(X_treino, y_treino), batch_size=batch_size, shuffle=True, generator=g)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size, shuffle=False)

    otimizador = _criarOtimizador(modelo, nome_otimizador, lr)
    pesos = torch.tensor(PESOS_HORIZONTE, dtype=torch.float32, device=dispositivo)
    parada = ParadaAntecipada(paciencia=paciencia)

    modelo.to(dispositivo)

    historico = {
        'perda_treino': [], 'perda_val': [],
        'mae_treino': [], 'mae_val': [],
        'melhor_epoca': 0
    }

    for epoca in range(epocas):
        modelo.train()
        perda_treino = 0.0
        mae_treino = 0.0

        for bx, by in treino_loader:
            bx, by = bx.to(dispositivo), by.to(dispositivo)

            otimizador.zero_grad()
            previsoes = modelo(bx)
            perda = _calcularPerdaPonderada(previsoes, by, pesos)
            perda.backward()

            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)

            otimizador.step()
            perda_treino += perda.item() * bx.size(0)
            mae_tr = _calcularMaePonderado(previsoes, by, pesos)
            mae_treino += mae_tr.item() * bx.size(0)

        perda_treino_media = perda_treino / len(treino_loader.dataset)
        mae_treino_medio = mae_treino / len(treino_loader.dataset)

        modelo.eval()
        perda_val = 0.0
        mae_val = 0.0
        with torch.no_grad():
            for bx, by in val_loader:
                bx, by = bx.to(dispositivo), by.to(dispositivo)
                previsoes = modelo(bx)
                perda = _calcularPerdaPonderada(previsoes, by, pesos)
                perda_val += perda.item() * bx.size(0)

                mae_v = _calcularMaePonderado(previsoes, by, pesos)
                mae_val += mae_v.item() * bx.size(0)

        perda_val_media = perda_val / len(val_loader.dataset)
        mae_val_medio = mae_val / len(val_loader.dataset)

        historico['perda_treino'].append(perda_treino_media)
        historico['perda_val'].append(perda_val_media)
        historico['mae_treino'].append(mae_treino_medio)
        historico['mae_val'].append(mae_val_medio)

        if mostrar_epocas:
            logging.info(f"      Época {epoca+1:03d}/{epocas:03d} | Loss Log-Cosh (T/V): {perda_treino_media:.4f} / {perda_val_media:.4f}")

        parada(perda_val_media, modelo)

        if parada.parar:
            break

    if parada.melhores_pesos is not None:
        modelo.load_state_dict(parada.melhores_pesos)

    historico['melhor_epoca'] = int(np.argmin(historico['perda_val']) + 1)

    return modelo, historico
