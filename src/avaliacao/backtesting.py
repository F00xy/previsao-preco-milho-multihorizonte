import pandas as pd
import numpy as np
import torch
from ..dados.janelamento import criarJanelasT3, criarTensores
from ..dados.escalonamento import EscalonadorDados
from .metricas import (calcularMetricasMultiPasso, converterRetornoParaPreco,
                       obterPrecosOrigem)
from ..modelos.lstm import ModeloLstm
from ..modelos.transformer import ModeloTransformer
from ..treinamento.treinador import treinarModelo

def walkForwardValidationNeural(dfTreinoTotal: pd.DataFrame, configuracoes: dict, modelo_tipo: str,
                                janela_observacao: int, lr: float, batch_size: int,
                                params_arquitetura: dict, seriePrecoOriginal: pd.Series = None,
                                nome_otimizador: str = 'AdamW') -> list:

    n_folds = configuracoes['otimizacao']['folds_walk_forward']
    tamanho_val = configuracoes['otimizacao']['tamanho_validacao_meses']
    horizonte = configuracoes['padrao']['horizonte']
    representacao = configuracoes['padrao']['representacao']
    coluna_alvo = configuracoes['dados']['coluna_alvo']
    dispositivo = 'cuda' if torch.cuda.is_available() and configuracoes['padrao']['usar_gpu'] else 'cpu'

    epocas = configuracoes['otimizacao'].get('epocas_otimizacao', 100)
    paciencia = configuracoes['otimizacao'].get('paciencia_otimizacao', 10)

    tamanho_total = len(dfTreinoTotal)
    tamanho_base = tamanho_total - (n_folds * tamanho_val)

    if tamanho_val < horizonte:
        raise ValueError(
            "A validacao de cada fold deve ter ao menos o tamanho do horizonte."
        )

    if tamanho_base <= janela_observacao + horizonte:
        raise ValueError("Dados insuficientes para este numero de folds e janela de observacao.")

    resultados_folds = []

    for k in range(n_folds):

        fim_treino_idx = tamanho_base + k * tamanho_val
        fim_val_idx = fim_treino_idx + tamanho_val

        inicio_contexto_val_idx = fim_treino_idx - janela_observacao

        df_treino = dfTreinoTotal.iloc[:fim_treino_idx].copy()
        df_val_contexto = dfTreinoTotal.iloc[inicio_contexto_val_idx : fim_val_idx].copy()

        escalonador = EscalonadorDados()
        df_treino_norm = escalonador.ajustarTransformar(df_treino)
        df_val_norm = escalonador.transformar(df_val_contexto)

        alvo_treino_norm = df_treino_norm[coluna_alvo]
        alvo_val_norm = df_val_norm[coluna_alvo]

        X_tr, y_tr, _ = criarJanelasT3(df_treino_norm, alvo_treino_norm, janela_observacao, horizonte)
        X_val, y_val, datas_val = criarJanelasT3(df_val_norm, alvo_val_norm, janela_observacao, horizonte)

        inicio_validacao = pd.Timestamp(dfTreinoTotal.index[fim_treino_idx])
        if (pd.to_datetime(datas_val.ravel()) < inicio_validacao).any():
            raise RuntimeError("A validacao contém alvos pertencentes ao treino.")

        ten_X_tr, ten_y_tr = criarTensores(X_tr, y_tr, dispositivo)
        ten_X_val, ten_y_val = criarTensores(X_val, y_val, dispositivo)

        dim_entrada = df_treino.shape[1]
        if modelo_tipo == 'lstm':
            modelo = ModeloLstm(dimensaoEntrada=dim_entrada, **params_arquitetura)
        elif modelo_tipo == 'transformer':
            modelo = ModeloTransformer(dimensaoEntrada=dim_entrada, **params_arquitetura)

        modelo, _ = treinarModelo(
            modelo=modelo,
            X_treino=ten_X_tr, y_treino=ten_y_tr,
            X_val=ten_X_val, y_val=ten_y_val,
            epocas=epocas,
            batch_size=batch_size,
            lr=lr,
            paciencia=paciencia,
            dispositivo=dispositivo,
            nome_otimizador=nome_otimizador
        )

        modelo.eval()
        with torch.no_grad():
            preds_norm = modelo(ten_X_val).cpu().numpy()

        n_amostras_val, n_passos = preds_norm.shape
        preds_revertido = np.zeros_like(preds_norm)
        for h in range(n_passos):
            preds_revertido[:, h] = escalonador.reverterTransformacaoColuna(preds_norm[:, h], coluna_alvo)

        if representacao == 'retorno' and seriePrecoOriginal is not None:
            preds_real = converterRetornoParaPreco(preds_revertido, datas_val, seriePrecoOriginal)
        else:
            preds_real = preds_revertido

        alvos_reais = np.zeros((n_amostras_val, n_passos))
        for i in range(n_amostras_val):
            for h in range(n_passos):
                alvos_reais[i, h] = seriePrecoOriginal.loc[pd.Timestamp(datas_val[i, h])]

        precos_origem = obterPrecosOrigem(datas_val, seriePrecoOriginal)
        metricas_multi = calcularMetricasMultiPasso(
            alvos_reais, preds_real, precos_origem
        )

        resultados_folds.append({
            'metricas': metricas_multi['ponderada'],
            'n_treino': fim_treino_idx
        })

    return resultados_folds
