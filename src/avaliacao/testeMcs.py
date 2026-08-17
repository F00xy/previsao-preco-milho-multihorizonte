import pandas as pd
from arch.bootstrap import MCS

def executarTesteMcs(erros_modelos: pd.DataFrame, alpha: float = 0.1,
                     semente: int = 42) -> tuple:

    mcs = MCS(erros_modelos, size=alpha, seed=semente)
    mcs.compute()

    return mcs.pvalues, mcs.included
