"""Sensibilidad al token de destinatario 'pablito' (sólo desarrollo). Uso: python src/sensibilidad_token.py <carpeta_oe2> <csv>"""
import sys, json, numpy as np, pandas as pd
sys.path.insert(0, sys.argv[1] + '/src')
from datos import cargar, texto_modelo; from pipeline import construir
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import recall_score, precision_score, f1_score, roc_auc_score
df = cargar(sys.argv[2]); man = pd.read_csv(sys.argv[1] + '/salidas/manifiesto_desarrollo.csv')
dev = df.set_index('hash').loc[man['hash']].reset_index(); y = dev.Label.values; g = man.grupo.values
txt = texto_modelo(dev).str.replace(r'(?i)pablito', ' ', regex=True).values
r = {k: [] for k in ['recall', 'precision', 'f1', 'auc']}
for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(txt, y, g):
    m = construir('combinada').fit(txt[tr], y[tr]); p = m.predict(txt[va]); s = m.predict_proba(txt[va])[:, 1]
    r['recall'].append(recall_score(y[va], p)); r['precision'].append(precision_score(y[va], p)); r['f1'].append(f1_score(y[va], p)); r['auc'].append(roc_auc_score(y[va], s))
print({k: (round(np.mean(v), 4), round(np.std(v, ddof=1), 4)) for k, v in r.items()})
print('dev phishing con pablito', int(pd.Series(texto_modelo(dev)).str.contains('(?i)pablito').sum()))
