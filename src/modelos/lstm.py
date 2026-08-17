import torch
import torch.nn as nn
from .modeloBase import ModeloBase

class ModeloLstm(ModeloBase):

    def __init__(self, dimensaoEntrada: int, dimensoesOcultas: list, dropouts: list = None):
        super().__init__()
        self.num_camadas = len(dimensoesOcultas)
        self.camadas_lstm = nn.ModuleList()
        self.camadas_dropout = nn.ModuleList()

        if dropouts is None:
            dropouts = [0.0] * max(0, self.num_camadas - 1)

        for i in range(self.num_camadas):
            input_size = dimensaoEntrada if i == 0 else dimensoesOcultas[i - 1]
            self.camadas_lstm.append(
                nn.LSTM(input_size=input_size, hidden_size=dimensoesOcultas[i],
                        num_layers=1, batch_first=True)
            )

            if i < self.num_camadas - 1:
                self.camadas_dropout.append(nn.Dropout(dropouts[i]))

        self.fc = nn.Linear(dimensoesOcultas[-1], 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i in range(self.num_camadas):
            x, _ = self.camadas_lstm[i](x)
            if i < self.num_camadas - 1:
                x = self.camadas_dropout[i](x)

        ultimo_passo = x[:, -1, :]
        saida = self.fc(ultimo_passo)
        return saida
