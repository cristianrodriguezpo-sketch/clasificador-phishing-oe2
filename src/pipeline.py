"""Pipeline de características (OE2) y estimadores candidatos (OE3).
El paso de limpieza forma parte del Pipeline para que entrenamiento, validación y la API
apliquen exactamente la misma transformación."""
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import FunctionTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from datos import limpiar_lote

def vect_palabras():
    return TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=20000,
                           sublinear_tf=True, lowercase=True)

def vect_caracteres():
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=20000,
                           sublinear_tf=True, lowercase=True)

def representacion(nombre):
    if nombre == "palabras": return vect_palabras()
    if nombre == "caracteres": return vect_caracteres()
    if nombre == "combinada":
        return FeatureUnion([("palabras", vect_palabras()), ("caracteres", vect_caracteres())])
    raise ValueError(nombre)

def construir(nombre_rep="combinada", clf=None, limpiar=True):
    clf = clf or LogisticRegression(max_iter=2000)
    pasos = [("limpieza", FunctionTransformer(limpiar_lote, validate=False))] if limpiar else []
    pasos += [("tfidf", representacion(nombre_rep)), ("clf", clf)]
    return Pipeline(pasos)
