from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import platform
import tempfile
from typing import Any

import numpy as np
import sklearn
from sklearn.preprocessing import StandardScaler
import torch

from ..dados.escalonamento import EscalonadorDados
from ..modelos.lstm import ModeloLstm
from ..modelos.transformer import ModeloTransformer

FORMATO_CHECKPOINT = "ic3_checkpoint_neural"
VERSAO_CHECKPOINT = 1

def _converterParaTiposSeguros(valor: Any) -> Any:

    if valor is None or isinstance(valor, (str, bool, int, float)):
        return valor
    if isinstance(valor, np.generic):
        return _converterParaTiposSeguros(valor.item())
    if isinstance(valor, (datetime, np.datetime64)):
        return str(valor)
    if hasattr(valor, "isoformat") and callable(valor.isoformat):
        return valor.isoformat()
    if isinstance(valor, Path):
        return str(valor)
    if isinstance(valor, dict):
        return {
            str(chave): _converterParaTiposSeguros(conteudo)
            for chave, conteudo in valor.items()
        }
    if isinstance(valor, (list, tuple, set)):
        return [_converterParaTiposSeguros(item) for item in valor]
    if isinstance(valor, np.ndarray):
        return _converterParaTiposSeguros(valor.tolist())

    return str(valor)

def _serializarEscalonador(escalonador: EscalonadorDados) -> dict:
    if escalonador.colunas is None or not hasattr(escalonador.escalonador, "scale_"):
        raise ValueError("O escalonador precisa estar ajustado antes de ser salvo.")

    scaler = escalonador.escalonador
    return {
        "classe": "StandardScaler",
        "colunas": list(escalonador.colunas),
        "copy": bool(scaler.copy),
        "with_mean": bool(scaler.with_mean),
        "with_std": bool(scaler.with_std),
        "mean": None if scaler.mean_ is None else scaler.mean_.tolist(),
        "scale": None if scaler.scale_ is None else scaler.scale_.tolist(),
        "var": None if scaler.var_ is None else scaler.var_.tolist(),
        "n_features_in": int(scaler.n_features_in_),
        "n_samples_seen": _converterParaTiposSeguros(scaler.n_samples_seen_),
        "feature_names_in": (
            scaler.feature_names_in_.tolist()
            if hasattr(scaler, "feature_names_in_")
            else list(escalonador.colunas)
        ),
    }

def _desserializarEscalonador(estado: dict) -> EscalonadorDados:
    if estado.get("classe") != "StandardScaler":
        raise ValueError("Tipo de escalonador nao suportado no checkpoint.")

    colunas = list(estado["colunas"])
    if len(colunas) != int(estado["n_features_in"]):
        raise ValueError("Checkpoint inconsistente: colunas e scaler divergem.")

    scaler = StandardScaler(
        copy=bool(estado["copy"]),
        with_mean=bool(estado["with_mean"]),
        with_std=bool(estado["with_std"]),
    )
    scaler.mean_ = (
        None if estado["mean"] is None else np.asarray(estado["mean"], dtype=float)
    )
    scaler.scale_ = (
        None if estado["scale"] is None else np.asarray(estado["scale"], dtype=float)
    )
    scaler.var_ = (
        None if estado["var"] is None else np.asarray(estado["var"], dtype=float)
    )
    scaler.n_features_in_ = int(estado["n_features_in"])

    n_amostras = estado["n_samples_seen"]
    if isinstance(n_amostras, list):
        scaler.n_samples_seen_ = np.asarray(n_amostras)
    else:
        scaler.n_samples_seen_ = n_amostras

    nomes_features = estado.get("feature_names_in")
    if nomes_features:
        scaler.feature_names_in_ = np.asarray(nomes_features, dtype=object)

    resultado = EscalonadorDados()
    resultado.escalonador = scaler
    resultado.colunas = colunas
    return resultado

def _construirModelo(tipo_modelo: str, parametros: dict) -> torch.nn.Module:
    if tipo_modelo == "lstm":
        return ModeloLstm(**parametros)
    if tipo_modelo == "transformer":
        return ModeloTransformer(**parametros)
    raise ValueError(f"Tipo de modelo nao suportado: {tipo_modelo!r}.")

def salvarCheckpointNeural(
    caminho: str,
    modelo: torch.nn.Module,
    escalonador: EscalonadorDados,
    tipo_modelo: str,
    parametros_modelo: dict,
    ordem_features: list[str],
    coluna_alvo: str,
    janela: int,
    representacao: str,
    seed: int,
    horizonte: int,
    datas_cortes: dict,
    melhor_epoca: int,
    epocas_treinadas: int,
    parametros_treinamento: dict,
    configuracoes: dict,
    metadados: dict | None = None,
) -> None:

    tipo_modelo = tipo_modelo.lower()
    ordem_features = list(ordem_features)
    if escalonador.colunas != ordem_features:
        raise ValueError("A ordem de features difere da ordem usada pelo escalonador.")
    if coluna_alvo not in ordem_features:
        raise ValueError("A coluna alvo nao consta na ordem de features.")
    if int(parametros_modelo.get("dimensaoEntrada", -1)) != len(ordem_features):
        raise ValueError("A dimensao de entrada nao corresponde ao numero de features.")

    pesos_cpu = {
        nome: tensor.detach().cpu().clone()
        for nome, tensor in modelo.state_dict().items()
    }
    pacote = {
        "formato": FORMATO_CHECKPOINT,
        "versao": VERSAO_CHECKPOINT,
        "criado_em_utc": datetime.now(timezone.utc).isoformat(),
        "modelo": {
            "tipo": tipo_modelo,
            "classe": modelo.__class__.__name__,
            "parametros_construtor": _converterParaTiposSeguros(parametros_modelo),
            "state_dict": pesos_cpu,
        },
        "preprocessamento": {
            "escalonador": _serializarEscalonador(escalonador),
            "ordem_features": ordem_features,
            "coluna_alvo": coluna_alvo,
            "janela_observacao": int(janela),
            "representacao": representacao,
            "horizonte": int(horizonte),
        },
        "treinamento": {
            "seed": int(seed),
            "melhor_epoca": int(melhor_epoca),
            "epocas_treinadas": int(epocas_treinadas),
            "parametros": _converterParaTiposSeguros(parametros_treinamento),
        },
        "dados": {
            "cortes": _converterParaTiposSeguros(datas_cortes),
        },
        "configuracoes": _converterParaTiposSeguros(configuracoes),
        "ambiente": {
            "python": platform.python_version(),
            "torch": str(torch.__version__),
            "numpy": str(np.__version__),
            "scikit_learn": str(sklearn.__version__),
        },
        "metadados": _converterParaTiposSeguros(metadados or {}),
    }

    caminho_absoluto = os.path.abspath(caminho)
    diretorio = os.path.dirname(caminho_absoluto)
    os.makedirs(diretorio, exist_ok=True)

    descritor, caminho_temporario = tempfile.mkstemp(
        prefix=".checkpoint_", suffix=".tmp", dir=diretorio
    )
    os.close(descritor)
    try:
        torch.save(pacote, caminho_temporario)
        os.replace(caminho_temporario, caminho_absoluto)
    finally:
        if os.path.exists(caminho_temporario):
            os.remove(caminho_temporario)

def carregarCheckpointNeural(
    caminho: str,
    dispositivo: str | torch.device = "cpu",
    modelo_legado: torch.nn.Module | None = None,
) -> dict:

    pacote = torch.load(caminho, map_location=dispositivo, weights_only=True)

    if (
        isinstance(pacote, dict)
        and pacote
        and all(isinstance(nome, str) and torch.is_tensor(valor)
                for nome, valor in pacote.items())
    ):
        if modelo_legado is None:
            raise ValueError(
                "Checkpoint legado contem somente pesos; informe modelo_legado."
            )
        modelo_legado.load_state_dict(pacote, strict=True)
        modelo_legado.to(dispositivo)
        modelo_legado.eval()
        return {
            "modelo": modelo_legado,
            "escalonador": None,
            "checkpoint": {"formato": "state_dict_legado", "versao": 0},
            "legado": True,
        }

    if not isinstance(pacote, dict):
        raise ValueError("Conteudo de checkpoint invalido.")
    if pacote.get("formato") != FORMATO_CHECKPOINT:
        raise ValueError("Formato de checkpoint desconhecido.")
    if pacote.get("versao") != VERSAO_CHECKPOINT:
        raise ValueError(
            f"Versao de checkpoint nao suportada: {pacote.get('versao')!r}."
        )

    dados_modelo = pacote.get("modelo", {})
    preprocessamento = pacote.get("preprocessamento", {})
    parametros_modelo = dados_modelo.get("parametros_construtor")
    if not isinstance(parametros_modelo, dict):
        raise ValueError("Parametros de construcao ausentes no checkpoint.")

    ordem_features = preprocessamento.get("ordem_features")
    if not isinstance(ordem_features, list):
        raise ValueError("Ordem de features ausente no checkpoint.")
    if int(parametros_modelo.get("dimensaoEntrada", -1)) != len(ordem_features):
        raise ValueError("Checkpoint inconsistente: arquitetura e features divergem.")

    modelo = _construirModelo(dados_modelo.get("tipo", ""), parametros_modelo)
    modelo.load_state_dict(dados_modelo.get("state_dict", {}), strict=True)
    modelo.to(dispositivo)
    modelo.eval()

    escalonador = _desserializarEscalonador(preprocessamento["escalonador"])
    if escalonador.colunas != ordem_features:
        raise ValueError("Checkpoint inconsistente: scaler e features divergem.")

    return {
        "modelo": modelo,
        "escalonador": escalonador,
        "checkpoint": pacote,
        "legado": False,
    }
