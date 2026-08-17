import warnings

import numpy as np

try:
    from pmdarima import auto_arima
except ModuleNotFoundError as erro:
    if erro.name != "pmdarima":
        raise
    auto_arima = None

class ModeloArimax:

    def __init__(self):
        self._resultado_estado = None
        self._indice_alvo = None
        self._numero_features = None
        self._usar_exogenas = None

    @staticmethod
    def _validarDados(dados: np.ndarray) -> np.ndarray:
        dados = np.asarray(dados, dtype=float)
        if dados.ndim != 2 or dados.shape[0] == 0 or dados.shape[1] == 0:
            raise ValueError("Os dados do ARIMA/ARIMAX devem ser uma matriz 2D não vazia.")
        if not np.isfinite(dados).all():
            raise ValueError("Os dados do ARIMA/ARIMAX contêm valores não finitos.")
        return dados

    def _separarAlvoExogenas(self, dados: np.ndarray):
        dados = self._validarDados(dados)
        if dados.shape[1] != self._numero_features:
            raise ValueError("As observações novas não possuem as mesmas features do ajuste.")

        alvo = dados[:, self._indice_alvo]
        exogenas = np.delete(dados, self._indice_alvo, axis=1)
        if not self._usar_exogenas:
            exogenas = None
        return alvo, exogenas

    def ajustar(self, dados_ajuste: np.ndarray, indice_alvo: int) -> None:

        dados_ajuste = self._validarDados(dados_ajuste)
        if not 0 <= indice_alvo < dados_ajuste.shape[1]:
            raise ValueError("Índice da coluna alvo inválido para o ARIMA/ARIMAX.")
        if auto_arima is None:
            raise ImportError("A dependência pmdarima é necessária para ajustar ARIMA/ARIMAX.")

        self._indice_alvo = indice_alvo
        self._numero_features = dados_ajuste.shape[1]
        self._usar_exogenas = dados_ajuste.shape[1] > 1
        alvo, exogenas = self._separarAlvoExogenas(dados_ajuste)

        try:
            with warnings.catch_warnings(), np.errstate(divide="ignore", invalid="ignore"):
                warnings.filterwarnings("ignore")
                modelo = auto_arima(
                    alvo,
                    X=exogenas,
                    seasonal=False,
                    suppress_warnings=True,
                    error_action="raise",
                    stepwise=True,
                    max_order=5,
                )
            self._resultado_estado = modelo.arima_res_
        except Exception as erro:
            raise RuntimeError("Falha no ajuste inicial do ARIMA/ARIMAX.") from erro

    def atualizarEstado(self, dados_novos: np.ndarray) -> None:

        if self._resultado_estado is None:
            raise RuntimeError("O ARIMA/ARIMAX deve ser ajustado antes da atualização.")

        alvo, exogenas = self._separarAlvoExogenas(dados_novos)
        try:
            self._resultado_estado = self._resultado_estado.append(
                alvo,
                exog=exogenas,
                refit=False,
            )
        except Exception as erro:
            raise RuntimeError("Falha ao atualizar o estado do ARIMA/ARIMAX.") from erro

    def prever(self, horizonte: int = 3, exog_futuro: np.ndarray = None) -> np.ndarray:

        if self._resultado_estado is None:
            raise RuntimeError("O ARIMA/ARIMAX deve ser ajustado antes da previsão.")
        if horizonte <= 0:
            raise ValueError("O horizonte deve ser positivo.")

        if self._usar_exogenas:
            if exog_futuro is None:
                raise ValueError("As exógenas futuras são obrigatórias para o ARIMAX.")
            exog_futuro = np.asarray(exog_futuro, dtype=float)
            numero_exogenas = self._numero_features - 1
            if exog_futuro.shape != (horizonte, numero_exogenas):
                raise ValueError(
                    "As exógenas futuras devem ter shape "
                    f"({horizonte}, {numero_exogenas})."
                )
            if not np.isfinite(exog_futuro).all():
                raise ValueError("As exógenas futuras contêm valores não finitos.")
        elif exog_futuro is not None:
            raise ValueError("Exógenas futuras foram fornecidas para um ARIMA sem exógenas.")

        try:
            previsao = self._resultado_estado.forecast(
                steps=horizonte,
                exog=exog_futuro,
            )
        except Exception as erro:
            raise RuntimeError("Falha na previsão do ARIMA/ARIMAX.") from erro

        previsao = np.asarray(previsao, dtype=float).reshape(-1)
        if previsao.shape != (horizonte,) or not np.isfinite(previsao).all():
            raise RuntimeError("O ARIMA/ARIMAX retornou uma previsão inválida.")
        return previsao
