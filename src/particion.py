"""Partición desarrollo/prueba estratificada por clase y preservando grupos."""
import hashlib
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEMILLA = 42

def particionar(df, grupos, semilla=SEMILLA):
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=semilla)
    dev_idx, test_idx = next(sgkf.split(df, df["Label"], groups=grupos))
    return dev_idx, test_idx

def manifiesto(df, idx, grupos, nombre, ruta):
    m = pd.DataFrame({"hash": df["hash"].iloc[idx].values,
                      "Label": df["Label"].iloc[idx].values,
                      "grupo": grupos[idx]}).sort_values("hash")
    m.to_csv(ruta, index=False)
    return hashlib.sha256(open(ruta, "rb").read()).hexdigest()
