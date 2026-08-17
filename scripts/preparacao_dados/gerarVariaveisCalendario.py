from pathlib import Path
caminhoArquivo = Path(__file__).resolve()
RAIZPROJETO = caminhoArquivo.parents[2]

import numpy as np
import pandas as pd

milho1D = pd.read_csv(RAIZPROJETO/'dados'/'processados'/'D1'/'Milho1DBrasil.csv')
milho1M = pd.read_csv(RAIZPROJETO/'dados'/'processados'/'M1'/'Milho1MBrasil.csv')

milho1D['data'] = pd.to_datetime(milho1D['data'])
milho1M['data'] = pd.to_datetime(milho1M['data'])

milho1DCal = pd.DataFrame({
    'data': milho1D['data'],
    'dia_semana': milho1D['data'].dt.dayofweek,
    'dia_mes': milho1D['data'].dt.day,
    'mes': milho1D['data'].dt.month,
})

milho1DCal['dia_semana_sin'] = np.sin(2 * np.pi * milho1DCal['dia_semana'] / 7)
milho1DCal['dia_semana_cos'] = np.cos(2 * np.pi * milho1DCal['dia_semana'] / 7)

milho1DCal['dia_mes_sin'] = np.sin(2 * np.pi * milho1DCal['dia_mes'] / 30)
milho1DCal['dia_mes_cos'] = np.cos(2 * np.pi * milho1DCal['dia_mes'] / 30)

milho1DCal['mes_sin'] = np.sin(2 * np.pi * milho1DCal['mes'] / 12)
milho1DCal['mes_cos'] = np.cos(2 * np.pi * milho1DCal['mes'] / 12)

milho1MCal = pd.DataFrame({
    'data': milho1M['data'],
    'mes': milho1M['data'].dt.month,
})

milho1MCal['mes_sin'] = np.sin(2 * np.pi * milho1MCal['mes'] / 12)
milho1MCal['mes_cos'] = np.cos(2 * np.pi * milho1MCal['mes'] / 12)

milho1DCal.to_csv(RAIZPROJETO/'dados'/'processados'/'D1'/'InfoDataMilho1D.csv', index=False)
milho1MCal.to_csv(RAIZPROJETO/'dados'/'processados'/'M1'/'InfoDataMilho1M.csv', index=False)
