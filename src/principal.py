import pandas as pd
import numpy as np
import logging
import torch
import json
import os
import copy
from .dados.carregador import carregarDadosM1
from .dados.divisao import dividirTreinoTeste
from .dados.escalonamento import EscalonadorDados
from .dados.janelamento import criarJanelasT3, criarTensores
from .modelos.lstm import ModeloLstm
from .modelos.transformer import ModeloTransformer
from .treinamento.treinador import treinarModelo
from .avaliacao.metricas import (converterRetornoParaPreco,
                                  calcularMetricasMultiPasso,
                                  obterPrecosOrigem)
from .otimizacao.buscaOptuna import otimizarHiperparametros
from .baselines.persistencia import Persistencia
from .baselines.mediaMovel import MediaMovel
from .baselines.arimax import ModeloArimax
from .avaliacao.testeMcs import executarTesteMcs
from .avaliacao.testeEstacionariedade import relatorioEstacionariedade
from .avaliacao.analiseErro import gerarRelatorioErro
from .avaliacao.curvaAprendizado import plotarCurvaAprendizado
from .uteis.checkpoint import salvarCheckpointNeural

def _reconstruirParamsPorCamada(melhores_parametros: dict, modelo_tipo: str) -> dict:

    params = {}

    if modelo_tipo == 'lstm':
        i = 0
        dimensoesOcultas = []
        while f'dimensaoOculta_{i}' in melhores_parametros:
            dimensoesOcultas.append(melhores_parametros.pop(f'dimensaoOculta_{i}'))
            i += 1

        dropouts = []
        i = 0
        while f'dropout_{i}' in melhores_parametros:
            dropouts.append(melhores_parametros.pop(f'dropout_{i}'))
            i += 1

        melhores_parametros.pop('numCamadas', None)

        params = {
            'dimensoesOcultas': dimensoesOcultas,
            'dropouts': dropouts
        }

    elif modelo_tipo == 'transformer':
        dimensaoModelo = melhores_parametros.pop('dimensaoModelo')
        numHeads = melhores_parametros.pop('numHeads')

        i = 0
        dimensoesFeedforward = []
        while f'dimensaoFeedforward_{i}' in melhores_parametros:
            dimensoesFeedforward.append(melhores_parametros.pop(f'dimensaoFeedforward_{i}'))
            i += 1

        dropouts = []
        i = 0
        while f'dropout_{i}' in melhores_parametros:
            dropouts.append(melhores_parametros.pop(f'dropout_{i}'))
            i += 1

        melhores_parametros.pop('numCamadas', None)

        params = {
            'dimensaoModelo': dimensaoModelo,
            'numHeads': numHeads,
            'dimensoesFeedforward': dimensoesFeedforward,
            'dropouts': dropouts
        }

    return params

def _obterAlvosPreco(datas_alvo: np.ndarray, seriePrecoOriginal: pd.Series) -> np.ndarray:

    n_amostras, horizonte = datas_alvo.shape
    alvos = np.zeros((n_amostras, horizonte))
    for i in range(n_amostras):
        for h in range(horizonte):
            alvos[i, h] = seriePrecoOriginal.loc[pd.Timestamp(datas_alvo[i, h])]
    return alvos

def _reverterMultiPasso(preds_norm: np.ndarray, escalonador, coluna_alvo: str) -> np.ndarray:

    n_amostras, horizonte = preds_norm.shape
    resultado = np.zeros_like(preds_norm)
    for h in range(horizonte):
        resultado[:, h] = escalonador.reverterTransformacaoColuna(preds_norm[:, h], coluna_alvo)
    return resultado

def _validarDatasAvaliacao(datas_alvo: np.ndarray, inicio_avaliacao) -> None:

    inicio_avaliacao = pd.Timestamp(inicio_avaliacao)
    if (pd.to_datetime(datas_alvo.ravel()) < inicio_avaliacao).any():
        raise RuntimeError("A avaliação contém alvos pertencentes ao treino.")

def _criarTabelaPrevisoesModelos(cenario_id: str, previsoes: dict,
                                  alvos_reais: np.ndarray,
                                  datas_alvo: np.ndarray,
                                  precos_origem: np.ndarray,
                                  nomes_modelos: list) -> pd.DataFrame:

    tabelas = []
    horizonte = alvos_reais.shape[1]

    for nome_modelo in nomes_modelos:
        if nome_modelo not in previsoes:
            continue

        dados = {
            'cenario': cenario_id,
            'modelo': nome_modelo,
            'preco_origem': precos_origem,
        }
        for passo in range(horizonte):
            sufixo = passo + 1
            dados[f'data_t{sufixo}'] = pd.to_datetime(datas_alvo[:, passo])
            dados[f'previsao_t{sufixo}'] = previsoes[nome_modelo][:, passo]
            dados[f'preco_real_t{sufixo}'] = alvos_reais[:, passo]

        tabelas.append(pd.DataFrame(dados))

    return pd.concat(tabelas, ignore_index=True) if tabelas else pd.DataFrame()

def avaliarNeuralNoTeste(modelo, df_treino_norm, df_teste_norm, escalonador, coluna_alvo,
                         janela, horizonte, dispositivo,
                         representacao, seriePrecoOriginal):

    inicio_contexto = len(df_treino_norm) - janela
    df_contexto = pd.concat([df_treino_norm.iloc[inicio_contexto:], df_teste_norm])
    alvo_contexto = df_contexto[coluna_alvo]

    X_te, y_te, datas_te = criarJanelasT3(df_contexto, alvo_contexto, janela, horizonte)
    _validarDatasAvaliacao(datas_te, df_teste_norm.index[0])

    ten_X_te, _ = criarTensores(X_te, y_te, dispositivo)
    modelo.eval()
    with torch.no_grad():
        preds_norm = modelo(ten_X_te).cpu().numpy()

    preds_revertido = _reverterMultiPasso(preds_norm, escalonador, coluna_alvo)

    if representacao == 'retorno':
        preds_real = converterRetornoParaPreco(preds_revertido, datas_te, seriePrecoOriginal)
    else:
        preds_real = preds_revertido

    alvos_reais = _obterAlvosPreco(datas_te, seriePrecoOriginal)

    precos_origem = obterPrecosOrigem(datas_te, seriePrecoOriginal)
    metricas_multi = calcularMetricasMultiPasso(
        alvos_reais, preds_real, precos_origem
    )

    erro_norm_abs = np.abs(y_te - preds_norm)
    mae_norm_t1 = np.mean(erro_norm_abs[:, 0])
    mae_norm_t2 = np.mean(erro_norm_abs[:, 1])
    mae_norm_t3 = np.mean(erro_norm_abs[:, 2])
    metricas_multi['mae_norm_ponderado'] = 0.2 * mae_norm_t1 + 0.2 * mae_norm_t2 + 0.6 * mae_norm_t3

    return metricas_multi, preds_real, alvos_reais, datas_te

def avaliarBaselineNoTeste(modelo_baseline, df_treino, df_teste, coluna_alvo,
                           janela, horizonte,
                           representacao, seriePrecoOriginal):

    inicio_contexto = len(df_treino) - janela
    df_contexto = pd.concat([df_treino.iloc[inicio_contexto:], df_teste])
    alvo_contexto = df_contexto[coluna_alvo]

    X_te, y_te, datas_te = criarJanelasT3(df_contexto, alvo_contexto, janela, horizonte)
    _validarDatasAvaliacao(datas_te, df_teste.index[0])

    indice_alvo = list(df_treino.columns).index(coluna_alvo)
    preds = modelo_baseline.prever(X_te, indice_alvo)

    if representacao == 'retorno':
        preds_real = converterRetornoParaPreco(preds, datas_te, seriePrecoOriginal)
    else:
        preds_real = preds

    alvos_reais = _obterAlvosPreco(datas_te, seriePrecoOriginal)

    precos_origem = obterPrecosOrigem(datas_te, seriePrecoOriginal)
    metricas_multi = calcularMetricasMultiPasso(
        alvos_reais, preds_real, precos_origem
    )

    return metricas_multi, preds_real, alvos_reais, datas_te

def avaliarArimaxNoTeste(modelo_arimax, df_ajuste, df_validacao, df_teste,
                         coluna_alvo, horizonte,
                         representacao, seriePrecoOriginal):

    if len(df_ajuste) == 0 or len(df_validacao) == 0:
        raise ValueError("Ajuste e validação devem conter observações para o ARIMA/ARIMAX.")
    if len(df_teste) < horizonte:
        raise ValueError("O teste deve conter ao menos um horizonte completo.")
    if not (
        list(df_ajuste.columns)
        == list(df_validacao.columns)
        == list(df_teste.columns)
    ):
        raise ValueError("Ajuste, validação e teste devem possuir as mesmas colunas.")

    numero_origens = len(df_teste) - horizonte + 1
    datas_te = np.array([
        df_teste.index[i : i + horizonte].to_numpy()
        for i in range(numero_origens)
    ])
    _validarDatasAvaliacao(datas_te, df_teste.index[0])

    indice_alvo = list(df_ajuste.columns).index(coluna_alvo)
    colunas_exog = [c for c in df_ajuste.columns if c != coluna_alvo]
    colunas_conhecidas_futuro = {"mes_sin", "mes_cos"}

    modelo_arimax.ajustar(df_ajuste.values, indice_alvo)
    modelo_arimax.atualizarEstado(df_validacao.values)

    previsoes = []
    for i in range(numero_origens):
        if i > 0:

            modelo_arimax.atualizarEstado(df_teste.iloc[[i - 1]].values)

        if colunas_exog:
            linha_origem = df_validacao.iloc[-1] if i == 0 else df_teste.iloc[i - 1]
            exog_futuro = np.empty((horizonte, len(colunas_exog)), dtype=float)
            for j, coluna in enumerate(colunas_exog):
                if coluna in colunas_conhecidas_futuro:
                    exog_futuro[:, j] = df_teste[coluna].iloc[
                        i : i + horizonte
                    ].values
                else:

                    exog_futuro[:, j] = linha_origem[coluna]
        else:
            exog_futuro = None

        previsoes.append(
            modelo_arimax.prever(horizonte, exog_futuro=exog_futuro)
        )

    preds = np.asarray(previsoes, dtype=float)

    if representacao == 'retorno':
        preds_real = converterRetornoParaPreco(preds, datas_te, seriePrecoOriginal)
    else:
        preds_real = preds

    alvos_reais = _obterAlvosPreco(datas_te, seriePrecoOriginal)

    precos_origem = obterPrecosOrigem(datas_te, seriePrecoOriginal)
    metricas_multi = calcularMetricasMultiPasso(
        alvos_reais, preds_real, precos_origem
    )

    return metricas_multi, preds_real, alvos_reais, datas_te

def _logMetricasMultiPasso(nome_modelo: str, metricas_multi: dict):

    met_ig = metricas_multi['igual']
    met_pd = metricas_multi['ponderada']
    met_t3 = metricas_multi['t3']

    logging.info(f"    {nome_modelo}:")
    logging.info(f"      [Igual]     MAE={met_ig['mae']:.4f}, RMSE={met_ig['rmse']:.4f}")
    logging.info(f"      [20-20-60]  MAE={met_pd['mae']:.4f}, RMSE={met_pd['rmse']:.4f}")
    logging.info(f"      [t+3]       MAE={met_t3['mae']:.4f}, RMSE={met_t3['rmse']:.4f}")

def _rodarCenario(configuracoes: dict, representacao: str, usar_exogenas: bool,
                  executar_testes: bool = True):

    exog_label = "com_exogenas" if usar_exogenas else "sem_exogenas"
    cenario_id = f"{representacao}_{exog_label}"
    pasta_cenario = f"experimentos/{cenario_id}"

    logging.info("=" * 60)
    logging.info(f"CENÁRIO: {cenario_id.upper()}")
    logging.info("=" * 60)

    cfg = copy.deepcopy(configuracoes)
    cfg['padrao']['representacao'] = representacao
    cfg['dados']['representacao'] = representacao
    cfg['dados']['usar_exogenas'] = usar_exogenas
    cfg['dados']['horizonte'] = cfg['padrao']['horizonte']

    df_bruto, seriePrecoOriginal = carregarDadosM1(
        cfg['dados']['caminho_dados_m1'], cfg['dados']
    )

    coluna_alvo = cfg['dados']['coluna_alvo']
    fracao_teste = cfg['dados']['fracao_teste']
    df_treino, df_teste = dividirTreinoTeste(df_bruto, fracao_teste)

    logging.info(f"  Dados: {len(df_bruto)} total | Treino: {len(df_treino)} | Teste: {len(df_teste)}")
    logging.info(f"  Colunas ({len(df_bruto.columns)}): {list(df_bruto.columns)}")

    os.makedirs(f"{pasta_cenario}/metricas", exist_ok=True)
    colunas_testar = [coluna_alvo]
    if usar_exogenas:
        colunas_testar += cfg['dados']['colunas_exogenas']
    colunas_disponiveis = [c for c in colunas_testar if c in df_treino.columns]

    relatorio_est = relatorioEstacionariedade(df_treino, colunas_disponiveis)
    relatorio_est.to_csv(f"{pasta_cenario}/metricas/estacionariedade.csv", index=False)

    janela_padrao = cfg['dados']['janela_observacao']
    horizonte = cfg['padrao']['horizonte']
    dispositivo = 'cuda' if torch.cuda.is_available() and cfg['padrao']['usar_gpu'] else 'cpu'

    resultados = {}
    previsoes = {}
    historicos = {}
    datas_teste = None
    alvos_finais = None

    if executar_testes:
        logging.info(f"  [{cenario_id}] Avaliando baselines...")

    if executar_testes and not usar_exogenas:
        b_pers = Persistencia()
        met_multi, pred, alv, dts = avaliarBaselineNoTeste(
            b_pers, df_treino, df_teste, coluna_alvo, janela_padrao, horizonte,
            representacao, seriePrecoOriginal
        )
        resultados['Persistencia'] = met_multi
        previsoes['Persistencia'] = pred
        alvos_finais = alv
        datas_teste = dts
        _logMetricasMultiPasso('Persistência', met_multi)

        b_mm = MediaMovel()
        met_multi, pred, _, _ = avaliarBaselineNoTeste(
            b_mm, df_treino, df_teste, coluna_alvo, janela_padrao, horizonte,
            representacao, seriePrecoOriginal
        )
        resultados['MediaMovel'] = met_multi
        previsoes['MediaMovel'] = pred
        _logMetricasMultiPasso('Média Móvel', met_multi)

    if executar_testes:
        b_arimax = ModeloArimax()

        tamanho_val_arima = max(horizonte, int(0.15 * len(df_treino)))
        df_ajuste_arima = df_treino.iloc[:-tamanho_val_arima].copy()
        df_validacao_arima = df_treino.iloc[-tamanho_val_arima:].copy()
        met_multi, pred, alv, dts = avaliarArimaxNoTeste(
            b_arimax,
            df_ajuste_arima,
            df_validacao_arima,
            df_teste,
            coluna_alvo,
            horizonte,
            representacao,
            seriePrecoOriginal,
        )
        tem_calendario = {'mes_sin', 'mes_cos'}.issubset(df_treino.columns)
        nome_arima = (
            'ARIMAX'
            if usar_exogenas
            else ('ARIMAX_Calendario' if tem_calendario else 'ARIMA')
        )
        resultados[nome_arima] = met_multi
        previsoes[nome_arima] = pred
        _logMetricasMultiPasso(nome_arima, met_multi)

        if usar_exogenas:
            alvos_finais = alv
            datas_teste = dts

    escalonador = None
    df_ajuste_final_norm = None
    df_val_final_norm = None
    df_treino_norm = None
    df_teste_norm = None

    if executar_testes:

        tamanho_val_final = max(horizonte, int(0.15 * len(df_treino)))
        df_ajuste_final = df_treino.iloc[:-tamanho_val_final].copy()
        df_val_final = df_treino.iloc[-tamanho_val_final:].copy()

        escalonador = EscalonadorDados()
        df_ajuste_final_norm = escalonador.ajustarTransformar(df_ajuste_final)
        df_val_final_norm = escalonador.transformar(df_val_final)
        df_treino_norm = escalonador.transformar(df_treino)
        df_teste_norm = escalonador.transformar(df_teste)

    for modelo_tipo in ['lstm', 'transformer']:
        logging.info(f"  [{cenario_id}] Otimizando {modelo_tipo.upper()}...")

        melhores_parametros = otimizarHiperparametros(
            df_treino,
            cfg,
            modelo_tipo,
            seriePrecoOriginal,
            pasta_saida=f"{pasta_cenario}/otimizacao",
        )
        logging.info(f"    Melhores params: {melhores_parametros}")

        janela = melhores_parametros.pop('janela_observacao')
        lr = melhores_parametros.pop('lr')
        batch_size = melhores_parametros.pop('batch_size')
        nome_otimizador = melhores_parametros.pop('otimizador', 'AdamW')

        params_modelo = _reconstruirParamsPorCamada(melhores_parametros, modelo_tipo)
        logging.info(f"    Arquitetura: {params_modelo}")
        logging.info(f"    Janela: {janela}, LR: {lr}, Batch: {batch_size}, Otimizador: {nome_otimizador}")

        if not executar_testes:
            continue

        if len(df_ajuste_final_norm) < janela + horizonte:
            raise ValueError("Dados insuficientes para treino com a janela selecionada.")

        alvo_treino_norm = df_ajuste_final_norm[coluna_alvo]
        X_tr, y_tr, _ = criarJanelasT3(
            df_ajuste_final_norm, alvo_treino_norm, janela, horizonte
        )
        ten_X_tr, ten_y_tr = criarTensores(X_tr, y_tr, dispositivo)

        df_contexto_val_final = pd.concat([
            df_ajuste_final_norm.iloc[-janela:],
            df_val_final_norm,
        ])
        alvo_val_final_norm = df_contexto_val_final[coluna_alvo]
        X_val, y_val, datas_val = criarJanelasT3(
            df_contexto_val_final,
            alvo_val_final_norm,
            janela,
            horizonte,
        )
        _validarDatasAvaliacao(datas_val, df_val_final_norm.index[0])
        ten_X_val_final, ten_y_val_final = criarTensores(
            X_val, y_val, dispositivo
        )

        dim_entrada = df_treino.shape[1]
        if modelo_tipo == 'lstm':
            modelo = ModeloLstm(dimensaoEntrada=dim_entrada, **params_modelo)
        else:
            modelo = ModeloTransformer(dimensaoEntrada=dim_entrada, **params_modelo)

        epocas_final = cfg['treinamento']['epocas']
        paciencia_final = cfg['treinamento']['paciencia_early_stopping']
        logging.info(f"    Treinando final ({epocas_final} épocas, paciência {paciencia_final})...")

        modelo, historico = treinarModelo(
            modelo=modelo,
            X_treino=ten_X_tr, y_treino=ten_y_tr,
            X_val=ten_X_val_final, y_val=ten_y_val_final,
            epocas=epocas_final,
            batch_size=batch_size,
            lr=lr,
            paciencia=paciencia_final,
            dispositivo=dispositivo,
            nome_otimizador=nome_otimizador,
            mostrar_epocas=True
        )

        n_epocas_treinadas = len(historico['perda_treino'])
        melhor_epoca = historico['melhor_epoca']
        logging.info(f"    Treinou {n_epocas_treinadas} épocas, melhor na época {melhor_epoca}")

        os.makedirs(f"{pasta_cenario}/figuras", exist_ok=True)
        plotarCurvaAprendizado(
            historico,
            titulo=f"Curva de Aprendizado — {modelo_tipo.upper()} ({cenario_id})",
            caminho_salvar=f"{pasta_cenario}/figuras/curva_aprendizado_{modelo_tipo}.png"
        )
        historicos[modelo_tipo.upper()] = historico

        met_multi, pred, _, _ = avaliarNeuralNoTeste(
            modelo, df_treino_norm, df_teste_norm, escalonador, coluna_alvo,
            janela, horizonte, dispositivo,
            representacao, seriePrecoOriginal
        )

        resultados[modelo_tipo.upper()] = met_multi
        previsoes[modelo_tipo.upper()] = pred
        _logMetricasMultiPasso(modelo_tipo.upper(), met_multi)

        perda_treino_melhor = historico['mae_treino'][melhor_epoca - 1]
        perda_val_melhor = historico['mae_val'][melhor_epoca - 1]
        perda_teste_melhor = met_multi['mae_norm_ponderado']
        logging.info(f"      [Comparativo 20-20-60 MAE - Escala Normalizada] Treino={perda_treino_melhor:.4f} | Validação={perda_val_melhor:.4f} | Teste={perda_teste_melhor:.4f}")

        if cfg['padrao']['salvar_checkpoints']:
            caminho_ckpt = f"{pasta_cenario}/checkpoints/melhor_{modelo_tipo}.pth"
            salvarCheckpointNeural(
                caminho=caminho_ckpt,
                modelo=modelo,
                escalonador=escalonador,
                tipo_modelo=modelo_tipo,
                parametros_modelo={
                    'dimensaoEntrada': dim_entrada,
                    **copy.deepcopy(params_modelo),
                },
                ordem_features=list(df_treino.columns),
                coluna_alvo=coluna_alvo,
                janela=janela,
                representacao=representacao,
                seed=cfg['padrao'].get('seed', 42),
                horizonte=horizonte,
                datas_cortes={
                    'treino_total': {
                        'inicio': df_treino.index[0],
                        'fim': df_treino.index[-1],
                    },
                    'ajuste_final': {
                        'inicio': df_ajuste_final.index[0],
                        'fim': df_ajuste_final.index[-1],
                    },
                    'validacao_final': {
                        'inicio': df_val_final.index[0],
                        'fim': df_val_final.index[-1],
                    },
                    'teste': {
                        'inicio': df_teste.index[0],
                        'fim': df_teste.index[-1],
                    },
                },
                melhor_epoca=melhor_epoca,
                epocas_treinadas=n_epocas_treinadas,
                parametros_treinamento={
                    'lr': lr,
                    'batch_size': batch_size,
                    'otimizador': nome_otimizador,
                    'epocas_maximas': epocas_final,
                    'paciencia_early_stopping': paciencia_final,
                },
                configuracoes=cfg,
                metadados={
                    'cenario_id': cenario_id,
                    'usar_exogenas': usar_exogenas,
                    'dispositivo_treinamento': dispositivo,
                    'quantidade_amostras': {
                        'ajuste_final': len(df_ajuste_final),
                        'validacao_final': len(df_val_final),
                        'treino_total': len(df_treino),
                        'teste': len(df_teste),
                    },
                },
            )

    if not executar_testes:
        return {
            'cenario_id': cenario_id,
            'resultados': resultados,
            'erros': {'igual': {}, 'ponderada': {}, 't3': {}},
            'previsoes_modelos': pd.DataFrame(),
        }

    precos_origem_teste = obterPrecosOrigem(datas_teste, seriePrecoOriginal)
    datas_t3 = pd.DatetimeIndex([datas_teste[i, 2] for i in range(len(datas_teste))])
    erros_cenario = {
        'igual': {},
        'ponderada': {},
        't3': {}
    }

    for mod_nome, pred_mod in previsoes.items():
        erro_abs = np.abs(alvos_finais - pred_mod)

        err_ig = 1/3 * erro_abs[:, 0] + 1/3 * erro_abs[:, 1] + 1/3 * erro_abs[:, 2]
        err_pd = 0.2 * erro_abs[:, 0] + 0.2 * erro_abs[:, 1] + 0.6 * erro_abs[:, 2]
        err_t3 = erro_abs[:, 2]

        erros_cenario['igual'][mod_nome] = pd.Series(err_ig, index=datas_t3)
        erros_cenario['ponderada'][mod_nome] = pd.Series(err_pd, index=datas_t3)
        erros_cenario['t3'][mod_nome] = pd.Series(err_t3, index=datas_t3)

    datas_t3 = pd.DatetimeIndex([datas_teste[i, 2] for i in range(len(datas_teste))])
    for mod_nome, pred_mod in previsoes.items():
        gerarRelatorioErro(
            y_true=alvos_finais[:, 2], y_pred=pred_mod[:, 2],
            datas=datas_t3, nome_modelo=mod_nome,
            pasta_saida=f"{pasta_cenario}/figuras"
        )

    for perspectiva in ['igual', 'ponderada', 't3']:
        linhas = []
        for nome_mod, met_multi in resultados.items():
            linha = {'modelo': nome_mod}
            linha.update(met_multi[perspectiva])
            linhas.append(linha)
        df_met = pd.DataFrame(linhas)
        df_met.to_csv(f"{pasta_cenario}/metricas/resultados_{perspectiva}.csv", index=False)

    os.makedirs(f"{pasta_cenario}/previsoes", exist_ok=True)
    df_preds = pd.DataFrame({
        mod: pred[:, 2] for mod, pred in previsoes.items()
    })
    df_preds['Real'] = alvos_finais[:, 2]
    df_preds['preco_origem'] = precos_origem_teste
    df_preds.index = datas_t3
    df_preds.to_csv(f"{pasta_cenario}/previsoes/previsoes_teste.csv")

    for mod_nome, pred_mod in previsoes.items():
        df_pred_full = pd.DataFrame(
            pred_mod,
            columns=['pred_t1', 'pred_t2', 'pred_t3']
        )
        df_alvo_full = pd.DataFrame(
            alvos_finais,
            columns=['real_t1', 'real_t2', 'real_t3']
        )
        df_full = pd.concat([df_pred_full, df_alvo_full], axis=1)
        df_full['preco_origem'] = precos_origem_teste
        df_full.to_csv(f"{pasta_cenario}/previsoes/previsoes_{mod_nome}_multi.csv", index=False)

    previsoes_modelos = _criarTabelaPrevisoesModelos(
        cenario_id, previsoes, alvos_finais, datas_teste,
        precos_origem_teste, list(previsoes)
    )
    if not previsoes_modelos.empty:
        caminho_previsoes_modelos = (
            f"{pasta_cenario}/previsoes/previsoes_modelos.csv"
        )
        previsoes_modelos.to_csv(caminho_previsoes_modelos, index=False)
        logging.info(
            f"  [{cenario_id}] Previsões e preços reais salvos em "
            f"{caminho_previsoes_modelos}"
        )

    for modelo_tipo, hist in historicos.items():
        hist_salvar = {k: (v if not isinstance(v, list) else v) for k, v in hist.items()}
        with open(f"{pasta_cenario}/metricas/historico_{modelo_tipo.lower()}.json", 'w') as f:
            json.dump(hist_salvar, f, indent=2)

    logging.info(f"  [{cenario_id}] Resultados salvos em {pasta_cenario}/")

    return {
        'cenario_id': cenario_id,
        'resultados': resultados,
        'erros': erros_cenario,
        'previsoes_modelos': previsoes_modelos,
    }

def rodarExperimento(configuracoes: dict, executar_testes: bool):

    logging.info("=" * 70)
    logging.info("EXPERIMENTO COMPLETO — PREVISÃO DO MILHO (t+1, t+2, t+3)")
    logging.info("Grid: 2 representações × 2 configs exógenas × 2 arquiteturas = 8 cenários neurais")
    logging.info("=" * 70)

    representacoes = [ 'retorno', 'nivel']
    configs_exogenas = [True, False]

    todos_resultados = {}

    for representacao in representacoes:
        for usar_exogenas in configs_exogenas:
            resultado_cenario = _rodarCenario(
                configuracoes, representacao, usar_exogenas, executar_testes
            )
            todos_resultados[resultado_cenario['cenario_id']] = resultado_cenario

    if not executar_testes:
        return

    logging.info("\n" + "=" * 70)
    logging.info("RESULTADOS CONSOLIDADOS — TODOS OS CENÁRIOS")
    logging.info("=" * 70)

    tabelas_previsoes_modelos = [
        resultado['previsoes_modelos']
        for resultado in todos_resultados.values()
        if not resultado['previsoes_modelos'].empty
    ]
    if tabelas_previsoes_modelos:
        caminho_previsoes_consolidadas = 'experimentos/previsoes_modelos.csv'
        pd.concat(tabelas_previsoes_modelos, ignore_index=True).to_csv(
            caminho_previsoes_consolidadas, index=False
        )
        logging.info(
            'Previsões e preços reais de todos os modelos salvos em '
            f'{caminho_previsoes_consolidadas}'
        )

    for perspectiva in ['igual', 'ponderada', 't3']:
        logging.info(f"\n  --- Perspectiva: {perspectiva.upper()} ---")
        linhas_consolidado = []
        for cenario_id, res in todos_resultados.items():
            for modelo, met_multi in res['resultados'].items():
                met = met_multi[perspectiva]
                linha = {'cenario': cenario_id, 'modelo': modelo}
                linha.update(met)
                linhas_consolidado.append(linha)
                logging.info(f"    {cenario_id:>25s} | {modelo:>13s} | MAE={met['mae']:.4f}, RMSE={met['rmse']:.4f}")

        if linhas_consolidado:
            df_consolidado = pd.DataFrame(linhas_consolidado)
            os.makedirs("experimentos", exist_ok=True)
            df_consolidado.to_csv(f"experimentos/resultados_consolidados_{perspectiva}.csv", index=False)

    logging.info(f"\nTabelas consolidadas salvas em experimentos/")

    logging.info("\n" + "=" * 70)
    logging.info("EXECUÇÃO DO TESTE MCS GLOBAL POR PERSPECTIVA")
    logging.info("=" * 70)

    for perspectiva in ['igual', 'ponderada', 't3']:
        logging.info(f"\n  --- Teste MCS: perspectiva {perspectiva.upper()} ---")

        erros_dict = {}
        for cenario_id, res in todos_resultados.items():
            for modelo, erro_serie in res['erros'][perspectiva].items():
                chave_col = f"{cenario_id}_{modelo}"
                erros_dict[chave_col] = erro_serie

        if erros_dict:
            df_erros_global = pd.DataFrame(erros_dict)

            df_erros_global_clean = df_erros_global.dropna()

            if df_erros_global_clean.empty:
                raise RuntimeError(
                    f"Não há datas comuns para o MCS {perspectiva}."
                )

            logging.info(f"    Timesteps válidos para o MCS (interseção): {len(df_erros_global_clean)} de {len(df_erros_global)}")

            p_valores, incluidos = executarTesteMcs(
                df_erros_global_clean,
                alpha=0.1,
                semente=configuracoes['padrao'].get('seed', 42),
            )
            logging.info(f"    Modelos incluídos no Confidence Set (alpha=0.1): {incluidos}")

            if isinstance(p_valores, pd.DataFrame):
                p_vals_1d = p_valores.iloc[:, 0].values
            else:
                p_vals_1d = p_valores.values

            df_p_valores = pd.DataFrame({
                'modelo_cenario': p_valores.index,
                'p-valor': p_vals_1d,
                'incluido': [m in incluidos for m in p_valores.index]
            }).sort_values(by='p-valor', ascending=False)

            caminho_mcs_csv = f"experimentos/mcs_global_{perspectiva}.csv"
            df_p_valores.to_csv(caminho_mcs_csv, index=False)
            logging.info(f"    Resultados detalhados do MCS salvos em {caminho_mcs_csv}")
        else:
            raise RuntimeError(
                f"Nenhuma série de erro disponível para o MCS {perspectiva}."
            )

    logging.info("\n" + "=" * 70)
    logging.info("EXPERIMENTO COMPLETO FINALIZADO")
    logging.info("=" * 70)
