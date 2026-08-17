from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np
import pickle
import os

class EscalonadorDados:

    def __init__(self):
        self.escalonador = StandardScaler()
        self.colunas = None

    def ajustarTransformar(self, df: pd.DataFrame) -> pd.DataFrame:

        self.colunas = df.columns.tolist()

        X_transformado = self.escalonador.fit_transform(df)

        return pd.DataFrame(X_transformado, index=df.index, columns=self.colunas)

    def transformar(self, df: pd.DataFrame) -> pd.DataFrame:

        X_transformado = self.escalonador.transform(df)
        return pd.DataFrame(X_transformado, index=df.index, columns=self.colunas)

    def reverterTransformacaoColuna(self, valores: np.ndarray, nome_coluna: str) -> np.ndarray:

        idx = self.colunas.index(nome_coluna)
        return valores * self.escalonador.scale_[idx] + self.escalonador.mean_[idx]

    def salvar(self, caminho: str):
        with open(caminho, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def carregar(caminho: str) -> 'EscalonadorDados':
        with open(caminho, 'rb') as f:
            return pickle.load(f)
