import numpy as np

class MediaMovel:

    def prever(self, X: np.ndarray, indice_alvo: int) -> np.ndarray:

        media = np.mean(X[:, :, indice_alvo], axis=1)
        return np.column_stack([media, media, media])
