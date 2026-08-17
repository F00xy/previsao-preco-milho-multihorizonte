from abc import ABC, abstractmethod
import torch.nn as nn
import torch

class ModeloBase(nn.Module, ABC):

    def __init__(self):
        super(ModeloBase, self).__init__()

    @abstractmethod
    def forward(self, x: torch.Tensor) -> torch.Tensor:

        pass
