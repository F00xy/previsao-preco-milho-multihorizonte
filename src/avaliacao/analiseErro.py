import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf

try:
    plt.style.use('seaborn-v0_8-whitegrid')
except OSError:
    pass

def plotarPrevisaoVsReal(y_true: np.ndarray, y_pred: np.ndarray,
                         datas=None, titulo: str = '',
                         caminho_salvar: str = None) -> None:

    y_true_np = np.array(y_true)
    y_pred_np = np.array(y_pred)
    eixo_x = datas if datas is not None else np.arange(len(y_true_np))

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(eixo_x, y_true_np, label='Real', linewidth=1.5)
    ax.plot(eixo_x, y_pred_np, label='Previsto', linewidth=1.5, linestyle='--')
    ax.set_title(titulo or 'Previsão vs Real')
    ax.set_xlabel('Tempo')
    ax.set_ylabel('Valor')
    ax.legend()
    fig.tight_layout()

    if caminho_salvar:
        os.makedirs(os.path.dirname(caminho_salvar), exist_ok=True)
        fig.savefig(caminho_salvar, dpi=150, bbox_inches='tight')
    plt.close(fig)

def plotarResiduos(y_true: np.ndarray, y_pred: np.ndarray,
                   titulo: str = '', caminho_salvar: str = None) -> None:

    residuos = np.array(y_true) - np.array(y_pred)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(titulo or 'Diagnóstico de Resíduos', fontsize=14)

    axes[0, 0].plot(residuos, linewidth=0.8)
    axes[0, 0].axhline(y=0, color='red', linestyle='--', linewidth=0.8)
    axes[0, 0].set_title('Resíduos ao longo do tempo')
    axes[0, 0].set_xlabel('Observação')
    axes[0, 0].set_ylabel('Resíduo')

    axes[0, 1].hist(residuos, bins='auto', edgecolor='black', alpha=0.7)
    axes[0, 1].set_title('Histograma dos Resíduos')
    axes[0, 1].set_xlabel('Resíduo')
    axes[0, 1].set_ylabel('Frequência')

    stats.probplot(residuos, dist='norm', plot=axes[1, 0])
    axes[1, 0].set_title('QQ-Plot')

    n_lags = min(40, len(residuos) // 2 - 1)
    if n_lags > 0:
        plot_acf(residuos, lags=n_lags, ax=axes[1, 1], title='ACF dos Resíduos')
    else:
        axes[1, 1].set_title('ACF dos Resíduos (obs. insuficientes)')

    fig.tight_layout(rect=[0, 0, 1, 0.96])

    if caminho_salvar:
        os.makedirs(os.path.dirname(caminho_salvar), exist_ok=True)
        fig.savefig(caminho_salvar, dpi=150, bbox_inches='tight')
    plt.close(fig)

def plotarErroTemporal(y_true: np.ndarray, y_pred: np.ndarray,
                       datas=None, titulo: str = '',
                       caminho_salvar: str = None) -> None:

    erro_abs = np.abs(np.array(y_true) - np.array(y_pred))
    eixo_x = datas if datas is not None else np.arange(len(erro_abs))

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.bar(eixo_x, erro_abs, color='salmon', alpha=0.8, width=0.8)
    ax.axhline(y=np.mean(erro_abs), color='darkred', linestyle='--',
               linewidth=1.0, label=f'Média = {np.mean(erro_abs):.4f}')
    ax.set_title(titulo or 'Erro Absoluto ao Longo do Tempo')
    ax.set_xlabel('Tempo')
    ax.set_ylabel('Erro Absoluto')
    ax.legend()
    fig.tight_layout()

    if caminho_salvar:
        os.makedirs(os.path.dirname(caminho_salvar), exist_ok=True)
        fig.savefig(caminho_salvar, dpi=150, bbox_inches='tight')
    plt.close(fig)

def gerarRelatorioErro(y_true: np.ndarray, y_pred: np.ndarray,
                       datas=None, nome_modelo: str = '',
                       pasta_saida: str = 'experimentos/figuras') -> None:

    os.makedirs(pasta_saida, exist_ok=True)

    sufixo = f'_{nome_modelo}' if nome_modelo else ''

    plotarPrevisaoVsReal(
        y_true, y_pred,
        datas=datas,
        titulo=f'Previsão vs Real — {nome_modelo}' if nome_modelo else 'Previsão vs Real',
        caminho_salvar=os.path.join(pasta_saida, f'previsao_vs_real{sufixo}.png'),
    )

    plotarResiduos(
        y_true, y_pred,
        titulo=f'Diagnóstico de Resíduos — {nome_modelo}' if nome_modelo else 'Diagnóstico de Resíduos',
        caminho_salvar=os.path.join(pasta_saida, f'residuos{sufixo}.png'),
    )

    plotarErroTemporal(
        y_true, y_pred,
        datas=datas,
        titulo=f'Erro Temporal — {nome_modelo}' if nome_modelo else 'Erro Temporal',
        caminho_salvar=os.path.join(pasta_saida, f'erro_temporal{sufixo}.png'),
    )
