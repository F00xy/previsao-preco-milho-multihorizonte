import numpy as np
import torch

class ParadaAntecipada:

    def __init__(self, paciencia: int = 15, delta: float = 0.0):
        self.paciencia = paciencia
        self.delta = delta
        self.contador = 0
        self.melhor_perda = np.inf
        self.parar = False
        self.melhores_pesos = None

    def __call__(self, perda_validacao: float, modelo: torch.nn.Module):
        if perda_validacao < self.melhor_perda - self.delta:
            self.melhor_perda = perda_validacao
            self.contador = 0

            self.melhores_pesos = {k: v.cpu().clone() for k, v in modelo.state_dict().items()}
        else:
            self.contador += 1
            if self.contador >= self.paciencia:
                self.parar = True
