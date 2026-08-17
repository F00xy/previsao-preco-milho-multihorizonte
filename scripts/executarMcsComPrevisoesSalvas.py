import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd

PROJETO_RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.append(PROJETO_RAIZ)
os.chdir(PROJETO_RAIZ)

from src.avaliacao.testeMcs import executarTesteMcs

COLUNAS_OBRIGATORIAS = {
    'cenario', 'modelo',
    'data_t1', 'data_t2', 'data_t3',
    'previsao_t1', 'previsao_t2', 'previsao_t3',
    'preco_real_t1', 'preco_real_t2', 'preco_real_t3',
}

def _criarSeriesDePerda(previsoes: pd.DataFrame) -> dict:

    previsoes = previsoes.copy()
    colunas_numericas = [
        'previsao_t1', 'previsao_t2', 'previsao_t3',
        'preco_real_t1', 'preco_real_t2', 'preco_real_t3',
    ]
    previsoes[colunas_numericas] = previsoes[colunas_numericas].apply(
        pd.to_numeric, errors='coerce'
    )
    previsoes['data_t3'] = pd.to_datetime(previsoes['data_t3'], errors='coerce')

    erros = {'igual': {}, 'ponderada': {}, 't3': {}}
    for (cenario, modelo), grupo in previsoes.groupby(['cenario', 'modelo']):
        grupo = grupo.sort_values('data_t3').dropna(
            subset=colunas_numericas + ['data_t3']
        )
        if grupo.empty:
            continue

        erro_abs = np.abs(
            grupo[['preco_real_t1', 'preco_real_t2', 'preco_real_t3']].to_numpy()
            - grupo[['previsao_t1', 'previsao_t2', 'previsao_t3']].to_numpy()
        )
        chave_modelo = f'{cenario}_{modelo}'
        indice = pd.DatetimeIndex(grupo['data_t3'])

        erros['igual'][chave_modelo] = pd.Series(
            erro_abs.mean(axis=1), index=indice
        )
        erros['ponderada'][chave_modelo] = pd.Series(
            0.2 * erro_abs[:, 0] + 0.2 * erro_abs[:, 1] + 0.6 * erro_abs[:, 2],
            index=indice,
        )
        erros['t3'][chave_modelo] = pd.Series(erro_abs[:, 2], index=indice)

    return erros

def _salvarResultadoMcs(p_valores, incluidos, caminho_saida: str) -> None:

    if isinstance(p_valores, pd.DataFrame):
        serie_p_valores = p_valores.iloc[:, 0]
    else:
        serie_p_valores = pd.Series(p_valores)

    resultado = pd.DataFrame({
        'modelo_cenario': serie_p_valores.index,
        'p-valor': serie_p_valores.to_numpy(),
        'incluido': [modelo in incluidos for modelo in serie_p_valores.index],
    }).sort_values('p-valor', ascending=False)
    resultado.to_csv(caminho_saida, index=False)

def executarMcsComPrevisoesSalvas(caminho_previsoes: str, alpha: float = 0.1,
                                  semente: int = 42) -> None:

    if not os.path.isfile(caminho_previsoes):
        raise FileNotFoundError(
            f'Arquivo de previsões não encontrado: {caminho_previsoes}'
        )

    previsoes = pd.read_csv(caminho_previsoes)
    colunas_ausentes = COLUNAS_OBRIGATORIAS.difference(previsoes.columns)
    if colunas_ausentes:
        raise ValueError(
            'O CSV não possui as colunas necessárias: '
            f"{', '.join(sorted(colunas_ausentes))}"
        )

    erros_por_perspectiva = _criarSeriesDePerda(previsoes)
    print('=' * 75)
    print('TESTE MCS A PARTIR DAS PREVISÕES SALVAS')
    print('=' * 75)
    print(f'Arquivo: {caminho_previsoes}')

    for perspectiva, erros_modelos in erros_por_perspectiva.items():
        print(f'\n--- Perspectiva: {perspectiva.upper()} ---')
        if len(erros_modelos) < 2:
            raise ValueError('O MCS requer ao menos dois modelos.')

        perdas = pd.DataFrame(erros_modelos).dropna()
        print(f'Timesteps válidos para o MCS: {len(perdas)}')
        if len(perdas) == 0:
            raise ValueError('Não há datas comuns entre os modelos para o MCS.')

        with warnings.catch_warnings(), np.errstate(divide='ignore', invalid='ignore'):
            warnings.filterwarnings('ignore')
            p_valores, incluidos = executarTesteMcs(
                perdas, alpha=alpha, semente=semente
            )

        caminho_saida = (
            f'experimentos/mcs_global_{perspectiva}_previsoes_salvas.csv'
        )
        _salvarResultadoMcs(p_valores, incluidos, caminho_saida)
        print(f'Modelos incluídos (alpha={alpha}): {list(incluidos)}')
        print(f'Resultado salvo em: {caminho_saida}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Executa o MCS usando previsões já salvas em CSV.'
    )
    parser.add_argument(
        '--arquivo',
        default='experimentos/previsoes_modelos.csv',
        help='Caminho do CSV consolidado de previsões.',
    )
    parser.add_argument(
        '--alpha', type=float, default=0.1,
        help='Nível de significância do MCS (padrão: 0.1).',
    )
    parser.add_argument(
        '--semente', type=int, default=42,
        help='Semente do bootstrap do MCS (padrão: 42).',
    )
    argumentos = parser.parse_args()
    executarMcsComPrevisoesSalvas(
        argumentos.arquivo, argumentos.alpha, argumentos.semente
    )
