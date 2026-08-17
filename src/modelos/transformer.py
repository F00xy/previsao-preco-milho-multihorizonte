import torch
import torch.nn as nn
import math
from .modeloBase import ModeloBase

class PositionalEncoding(nn.Module):

    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1), :]
        return x

class ModeloTransformer(ModeloBase):

    def __init__(self, dimensaoEntrada: int, dimensaoModelo: int, numHeads: int,
                 dimensoesFeedforward: list, dropouts: list):
        super().__init__()
        self.num_camadas = len(dimensoesFeedforward)

        self.projecao_entrada = nn.Linear(dimensaoEntrada, dimensaoModelo)
        self.pos_encoder = PositionalEncoding(dimensaoModelo)
        self.dropout_entrada = nn.Dropout(dropouts[0] if dropouts else 0.1)

        self.encoder_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=dimensaoModelo,
                nhead=numHeads,
                dim_feedforward=dimensoesFeedforward[i],
                dropout=dropouts[i],
                batch_first=True
            )
            for i in range(self.num_camadas)
        ])

        self.fc = nn.Linear(dimensaoModelo, 3)

    def _gerarMascaraCausal(self, tamanho: int, dispositivo: torch.device) -> torch.Tensor:

        mascara = nn.Transformer.generate_square_subsequent_mask(tamanho, device=dispositivo)
        return mascara

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        x = self.projecao_entrada(x)
        x = self.pos_encoder(x)
        x = self.dropout_entrada(x)

        mascara_causal = self._gerarMascaraCausal(x.size(1), x.device)

        for layer in self.encoder_layers:
            x = layer(x, src_mask=mascara_causal)

        representacao = x.mean(dim=1)
        saida = self.fc(representacao)
        return saida
