import optuna
from optuna.samplers import TPESampler
import json
import os
import pickle
import pandas as pd
import numpy as np
import torch
from ..avaliacao.backtesting import walkForwardValidationNeural

def objetivo(trial: optuna.Trial, dfTreinoTotal: pd.DataFrame, configuracoes: dict,
             modelo_tipo: str, seriePrecoOriginal: pd.Series = None) -> float:

    cfg_modelo = configuracoes['modelos'][modelo_tipo]

    janela_observacao = trial.suggest_categorical('janela_observacao', cfg_modelo['janela_opcoes'])

    lr = trial.suggest_float('lr',
                             configuracoes['otimizacao']['lr_min'],
                             configuracoes['otimizacao']['lr_max'],
                             log=True)

    batch_size = trial.suggest_categorical('batch_size',
                                           configuracoes['otimizacao']['batch_size_opcoes'])

    nome_otimizador = trial.suggest_categorical('otimizador',
                                                 configuracoes['otimizacao']['otimizador_opcoes'])

    params_arquitetura = {}

    if modelo_tipo == 'lstm':
        numCamadas = trial.suggest_int('numCamadas', cfg_modelo['camadas_min'], cfg_modelo['camadas_max'])

        dimensoesOcultas = []
        for i in range(numCamadas):
            dim = trial.suggest_categorical(f'dimensaoOculta_{i}', cfg_modelo['dimensao_oculta_opcoes'])
            dimensoesOcultas.append(dim)

        dropouts = []
        for i in range(numCamadas - 1):
            drop = trial.suggest_categorical(f'dropout_{i}', cfg_modelo['dropout_opcoes'])
            dropouts.append(drop)

        params_arquitetura = {
            'dimensoesOcultas': dimensoesOcultas,
            'dropouts': dropouts
        }

    elif modelo_tipo == 'transformer':

        numHeads = trial.suggest_categorical('numHeads', cfg_modelo['num_heads_opcoes'])

        dimensao_opcoes_validas = [d for d in cfg_modelo['dimensao_modelo_opcoes'] if d % numHeads == 0]
        if not dimensao_opcoes_validas:
            dimensao_opcoes_validas = [numHeads * k for k in range(2, 9)
                                       if numHeads * k >= cfg_modelo['dimensao_modelo_opcoes'][0]
                                       and numHeads * k <= cfg_modelo['dimensao_modelo_opcoes'][-1]]
        if not dimensao_opcoes_validas:
            dimensao_opcoes_validas = [numHeads * 4]
        dimensaoModelo = trial.suggest_categorical('dimensaoModelo', dimensao_opcoes_validas)

        numCamadas = trial.suggest_int('numCamadas', cfg_modelo['camadas_min'], cfg_modelo['camadas_max'])

        dimensoesFeedforward = []
        dropouts = []
        for i in range(numCamadas):
            ff = trial.suggest_categorical(f'dimensaoFeedforward_{i}', cfg_modelo['dimensao_feedforward_opcoes'])
            dimensoesFeedforward.append(ff)

            drop = trial.suggest_categorical(f'dropout_{i}', cfg_modelo['dropout_opcoes'])
            dropouts.append(drop)

        params_arquitetura = {
            'dimensaoModelo': dimensaoModelo,
            'numHeads': numHeads,
            'dimensoesFeedforward': dimensoesFeedforward,
            'dropouts': dropouts
        }
    else:
        raise ValueError(f"Tipo de modelo '{modelo_tipo}' não suportado.")

    resultados_folds = walkForwardValidationNeural(
        dfTreinoTotal=dfTreinoTotal,
        configuracoes=configuracoes,
        modelo_tipo=modelo_tipo,
        janela_observacao=janela_observacao,
        lr=lr,
        batch_size=batch_size,
        params_arquitetura=params_arquitetura,
        seriePrecoOriginal=seriePrecoOriginal,
        nome_otimizador=nome_otimizador
    )

    maes = np.array([r['metricas']['mae'] for r in resultados_folds])
    pesos = np.array([np.sqrt(r['n_treino']) for r in resultados_folds])
    pesos = pesos / pesos.sum()

    mae_ponderado = np.sum(maes * pesos)
    return mae_ponderado

def otimizarHiperparametros(dfTreinoTotal: pd.DataFrame, configuracoes: dict,
                            modelo_tipo: str, seriePrecoOriginal: pd.Series = None,
                            pasta_saida: str = None) -> dict:

    semente = configuracoes['padrao'].get('seed', 42)
    estudo = optuna.create_study(
        direction='minimize',
        sampler=TPESampler(seed=semente)
    )
    estudo.optimize(
        lambda trial: objetivo(trial, dfTreinoTotal, configuracoes, modelo_tipo, seriePrecoOriginal),
        n_trials=configuracoes['otimizacao']['n_trials']
    )

    melhores_parametros = dict(estudo.best_trial.params)

    if pasta_saida is not None:
        os.makedirs(pasta_saida, exist_ok=True)

        resumo = {
            'modelo': modelo_tipo,
            'semente': semente,
            'melhor_trial': estudo.best_trial.number,
            'melhor_valor': estudo.best_value,
            'parametros': melhores_parametros,
        }
        with open(
            os.path.join(pasta_saida, f'melhores_parametros_{modelo_tipo}.json'),
            'w', encoding='utf-8'
        ) as arquivo:
            json.dump(resumo, arquivo, ensure_ascii=False, indent=2)

        estudo.trials_dataframe().to_csv(
            os.path.join(pasta_saida, f'trials_optuna_{modelo_tipo}.csv'),
            index=False,
        )
        with open(
            os.path.join(pasta_saida, f'estudo_optuna_{modelo_tipo}.pkl'), 'wb'
        ) as arquivo:
            pickle.dump(estudo, arquivo)

    return melhores_parametros
