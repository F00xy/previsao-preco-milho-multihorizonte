import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

executar_testes = True

def executarExperimentoCompleto(executar_testes: bool = False) -> None:

    from src.uteis.sementes import fixarSementes
    from src.uteis.registro import configurarRegistro, carregarConfiguracoes
    from src.principal import rodarExperimento

    projeto_raiz = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
    os.chdir(projeto_raiz)

    caminho_config = os.path.join(projeto_raiz, 'configuracoes')
    pasta_logs = os.path.join(projeto_raiz, 'experimentos', 'logs')

    configuracoes = carregarConfiguracoes(caminho_base=caminho_config)
    fixarSementes(configuracoes['padrao'].get('seed', 42))
    configurarRegistro(pasta_logs=pasta_logs)

    rodarExperimento(configuracoes, executar_testes)

if __name__ == "__main__":
    executarExperimentoCompleto(executar_testes)
