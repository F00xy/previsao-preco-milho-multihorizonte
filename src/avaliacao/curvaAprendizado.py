import os
import numpy as np
import matplotlib.pyplot as plt

try:
    plt.style.use('seaborn-v0_8-whitegrid')
except OSError:
    pass

def plotarCurvaAprendizado(historico: dict, titulo: str = '',
                           caminho_salvar: str = None) -> None:

    epocas = np.arange(1, len(historico['perda_treino']) + 1)
    melhor = historico.get('melhor_epoca', len(epocas))
    total_epocas = len(epocas)

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(epocas, historico['perda_treino'], label='Treino', linewidth=1.5, color='#2196F3')
    ax.plot(epocas, historico['perda_val'], label='Validação', linewidth=1.5, color='#FF5722')

    ax.axvline(x=melhor, color='#4CAF50', linestyle='--', linewidth=1.0, alpha=0.8,
               label=f'Melhor época: {melhor}')

    ax.set_xlabel('Época')
    ax.set_ylabel('Perda (MAE)')
    ax.set_title(titulo or f'Curva de Aprendizado ({total_epocas} épocas, melhor: {melhor})')
    ax.legend()
    ax.set_xlim(1, total_epocas)
    fig.tight_layout()

    if caminho_salvar:
        os.makedirs(os.path.dirname(caminho_salvar), exist_ok=True)
        fig.savefig(caminho_salvar, dpi=150, bbox_inches='tight')
    plt.close(fig)
