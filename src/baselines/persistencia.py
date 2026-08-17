import numpy as np

class Persistencia:

    def prever(self, X: np.ndarray, indice_alvo: int) -> np.ndarray:

        ultimo_valor = X[:, -1, indice_alvo]
        return np.column_stack([ultimo_valor, ultimo_valor, ultimo_valor])
