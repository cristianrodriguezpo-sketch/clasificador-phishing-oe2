"""Prueba de humo del pipeline (OE2) y análisis de atajos.
Usa EXCLUSIVAMENTE la partición de desarrollo (manifiesto_desarrollo.csv).
El conjunto de prueba sellado no se lee en este script.
Uso: python src/humo.py <csv_spaphish> <carpeta_salidas>"""
import sys, os, json, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import recall_score, precision_score, f1_score, roc_auc_score, balanced_accuracy_score
from datos import cargar, texto_modelo, limpiar_lote
from pipeline import construir
from particion import SEMILLA

csv, out = sys.argv[1], sys.argv[2]
df = cargar(csv)
man = pd.read_csv(f"{out}/manifiesto_desarrollo.csv")
assert not set(man["hash"]) & set(pd.read_csv(f"{out}/manifiesto_prueba_SELLADO.csv", usecols=["hash"])["hash"])
dev = df.set_index("hash").loc[man["hash"]].reset_index()
y = dev["Label"].values; g = man["grupo"].values
txt = texto_modelo(dev)
txt_limpio = pd.Series(limpiar_lote(txt.tolist()))

def tabular(cols):
    return Pipeline([("esc", StandardScaler()), ("clf", LogisticRegression(max_iter=2000))]), dev[cols].astype(float).values

anio = dev["fecha"].dt.year
X_anio = anio.fillna(anio.median()).values.reshape(-1, 1)
X_len = np.log1p(txt.str.len().values).reshape(-1, 1)
X_len_l = np.log1p(txt_limpio.str.len().values).reshape(-1, 1)
lin = lambda: Pipeline([("esc", StandardScaler()), ("clf", LogisticRegression(max_iter=2000))])

experimentos = {
 # nombre: (fábrica de modelo, X)
 "texto_palabras_limpio": (lambda: construir("palabras"), txt.values),
 "texto_caracteres_limpio": (lambda: construir("caracteres"), txt.values),
 "texto_combinada_limpio": (lambda: construir("combinada"), txt.values),
 "texto_palabras_crudo": (lambda: construir("palabras", limpiar=False), txt.values),
 "texto_caracteres_crudo": (lambda: construir("caracteres", limpiar=False), txt.values),
 "texto_combinada_crudo": (lambda: construir("combinada", limpiar=False), txt.values),
 "atajo_metadatos": (lin, dev[["url_count", "attachments_count", "hops_count"]].astype(float).values),
 "atajo_longitud_cruda": (lin, X_len),
 "atajo_longitud_limpia": (lin, X_len_l),
 "atajo_anio": (lin, X_anio),
}
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
pliegues = list(cv.split(txt, y, groups=g))
for tr, va in pliegues:
    assert not set(g[tr]) & set(g[va])
R = {"n_desarrollo": int(len(dev)), "clases": {int(k): int(v) for k, v in pd.Series(y).value_counts().items()},
     "pliegues": [{"entrenamiento": int(len(tr)), "validacion": int(len(va)),
                   "phishing_validacion": int(y[va].sum())} for tr, va in pliegues], "resultados": {}}
for nombre, (fab, X) in experimentos.items():
    m = {k: [] for k in ["recall", "precision", "f1", "auc", "bal_acc", "seg"]}
    for tr, va in pliegues:
        t0 = time.time(); mod = fab().fit(X[tr], y[tr])
        p = mod.predict(X[va]); s = mod.predict_proba(X[va])[:, 1]; m["seg"].append(time.time() - t0)
        m["recall"].append(recall_score(y[va], p)); m["precision"].append(precision_score(y[va], p, zero_division=0))
        m["f1"].append(f1_score(y[va], p)); m["auc"].append(roc_auc_score(y[va], s)); m["bal_acc"].append(balanced_accuracy_score(y[va], p))
    R["resultados"][nombre] = {k: {"media": round(float(np.mean(v)), 4), "de": round(float(np.std(v, ddof=1)), 4),
                                   "pliegues": [round(float(x), 4) for x in v]} for k, v in m.items()}
    print(nombre, {k: R["resultados"][nombre][k]["media"] for k in m})
# términos con mayor peso del modelo de palabras (limpio y crudo), ajustado sobre todo el desarrollo
for var, lim in [("limpio", True), ("crudo", False)]:
    mod = construir("palabras", limpiar=lim).fit(txt.values, y)
    voc = np.array(mod.named_steps["tfidf"].get_feature_names_out()); c = mod.named_steps["clf"].coef_[0]
    o = np.argsort(c)
    R[f"terminos_{var}"] = {"phishing": voc[o[::-1][:15]].tolist(), "legitimo": voc[o[:15]].tolist()}
json.dump(R, open(f"{out}/humo_desarrollo.json", "w"), ensure_ascii=False, indent=1)
