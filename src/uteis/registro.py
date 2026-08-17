import logging
import os
import yaml

def configurarRegistro(pasta_logs: str = "experimentos/logs"):

    os.makedirs(pasta_logs, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(pasta_logs, "experimento.log"), mode='w'),
            logging.StreamHandler()
        ]
    )

def carregarConfiguracoes(caminho_base: str = "configuracoes") -> dict:

    configuracoes = {}
    for arquivo in os.listdir(caminho_base):
        if arquivo.endswith('.yaml'):
            chave = arquivo.split('.')[0]
            with open(os.path.join(caminho_base, arquivo), 'r') as f:
                configuracoes[chave] = yaml.safe_load(f)

    pasta_modelos = os.path.join(caminho_base, "modelos")
    configuracoes['modelos'] = {}
    if os.path.exists(pasta_modelos):
        for arquivo in os.listdir(pasta_modelos):
            if arquivo.endswith('.yaml'):
                chave = arquivo.split('.')[0]
                with open(os.path.join(pasta_modelos, arquivo), 'r') as f:
                    configuracoes['modelos'][chave] = yaml.safe_load(f)

    return configuracoes
