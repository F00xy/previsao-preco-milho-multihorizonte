import torch
import numpy as np
import random
import os

def fixarSementes(semente: int = 42):

    random.seed(semente)
    os.environ['PYTHONHASHSEED'] = str(semente)
    np.random.seed(semente)
    torch.manual_seed(semente)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(semente)
        torch.cuda.manual_seed_all(semente)

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
