"""Carga, normalización y auditoría de SpaPhish v5 (OE2)."""
import hashlib, re, unicodedata
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

SHA256_OFICIAL = "656b2245d58da72d640680e5c2a168673a130b38607f2a427c773bbb167e995e"
CAMPOS_MODELO = ["subject", "body"]          # únicos campos que ingresan al modelo
URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.I)

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def cargar(path):
    # Nota: el README declara separador ";", pero el archivo v5 usa "," y BOM UTF-8.
    df = pd.read_csv(path, sep=",", encoding="utf-8-sig")
    df["subject"] = df["subject"].fillna("")
    df["body"] = df["body"].fillna("")
    df["fecha"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
    return df

def texto_modelo(df, normalizar_urls=False):
    t = (df["subject"].astype(str) + "\n" + df["body"].astype(str))
    if normalizar_urls: t = t.str.replace(URL_RE, " URLTOKEN ", regex=True)
    return t

def normalizar(t):
    t = unicodedata.normalize("NFKC", str(t)).lower()
    return re.sub(r"\s+", " ", t).strip()

def grupos_casi_duplicados(textos, umbral=0.8, k=5):
    """Agrupa mensajes cuya similitud de Jaccard sobre k-gramas de carácter >= umbral."""
    norm = [normalizar(t) for t in textos]
    X = CountVectorizer(analyzer="char", ngram_range=(k, k), binary=True).fit_transform(norm)
    X = X.astype(np.int32)
    inter = (X @ X.T).toarray()
    tam = np.asarray(X.sum(axis=1)).ravel()
    union = tam[:, None] + tam[None, :] - inter
    jac = np.divide(inter, union, out=np.zeros_like(inter, dtype=float), where=union > 0)
    n = len(norm); padre = list(range(n))
    def raiz(i):
        while padre[i] != i:
            padre[i] = padre[padre[i]]; i = padre[i]
        return i
    ii, jj = np.where(np.triu(jac >= umbral, k=1))
    for a, b in zip(ii, jj):
        ra, rb = raiz(a), raiz(b)
        if ra != rb: padre[rb] = ra
    g = np.array([raiz(i) for i in range(n)])
    _, g = np.unique(g, return_inverse=True)
    return g, jac

# --- Limpieza anti-atajos (decisión derivada de la auditoría, 07/12/2026) ---
# La auditoría mostró artefactos de formato que difieren por clase y no por el fenómeno:
# saltos de línea (85 % legítimos vs 20 % phishing), URLs visibles (50 % vs 10 %),
# etiquetas HTML (16 % vs 1 %), marcadores "[image: ...]" y direcciones de correo.
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
HTML_RE = re.compile(r"</?[a-zA-Z][^>]{0,200}>")
IMG_RE = re.compile(r"\[image:[^\]]*\]", re.I)

def limpiar_texto(t):
    t = str(t)
    t = URL_RE.sub(" ", t)
    t = EMAIL_RE.sub(" ", t)
    t = HTML_RE.sub(" ", t)
    t = IMG_RE.sub(" ", t)
    t = unicodedata.normalize("NFKC", t)
    return re.sub(r"\s+", " ", t).strip()

def limpiar_lote(textos):
    return [limpiar_texto(t) for t in textos]
