"""Pruebas de verificación del OE2 (sección 9.8). Ejecutar: SPAPHISH_CSV=<ruta> pytest -q tests"""
import os, sys, hashlib
import numpy as np, pandas as pd, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from datos import cargar, texto_modelo, grupos_casi_duplicados, limpiar_texto, CAMPOS_MODELO, sha256, SHA256_OFICIAL
from particion import particionar
from pipeline import construir
from sklearn.model_selection import StratifiedGroupKFold

CSV = os.environ.get("SPAPHISH_CSV")
SAL = os.path.join(os.path.dirname(__file__), "..", "salidas")
pytestmark = pytest.mark.skipif(not CSV, reason="definir SPAPHISH_CSV")

@pytest.fixture(scope="module")
def datos():
    df = cargar(CSV); g, _ = grupos_casi_duplicados(texto_modelo(df).tolist()); return df, g

def test_archivo_es_la_version_publicada():
    assert sha256(CSV) == SHA256_OFICIAL

def test_sin_solapamiento_de_correos_ni_grupos(datos):
    df, g = datos; dev, test = particionar(df, g)
    assert not set(df.hash.iloc[dev]) & set(df.hash.iloc[test])
    assert not set(g[dev]) & set(g[test])

def test_particion_reproducible_y_coincide_con_manifiesto(datos):
    df, g = datos
    a = particionar(df, g); b = particionar(df, g)
    assert (a[1] == b[1]).all()
    man = pd.read_csv(os.path.join(SAL, "manifiesto_prueba_SELLADO.csv"))
    assert set(man.hash) == set(df.hash.iloc[a[1]])

def test_ambas_clases_en_cada_pliegue_de_desarrollo(datos):
    df, g = datos; dev, _ = particionar(df, g)
    for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=42).split(dev, df.Label.iloc[dev], g[dev]):
        assert df.Label.iloc[dev].iloc[va].nunique() == 2

def test_entrada_solo_asunto_y_cuerpo():
    assert CAMPOS_MODELO == ["subject", "body"]

def test_limpieza_elimina_artefactos():
    t = limpiar_texto("Hola\n\nver https://x.cl/a <b>aquí</b> [image: logo.png] a@b.cl")
    assert "http" not in t and "<b>" not in t and "[image" not in t and "@" not in t and "\n" not in t

def test_vocabulario_se_ajusta_solo_con_entrenamiento(datos):
    df, g = datos; dev, _ = particionar(df, g)
    X = texto_modelo(df.iloc[dev]).values; y = df.Label.iloc[dev].values
    tr, va = next(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(X, y, g[dev]))
    p = construir("palabras").fit(X[tr], y[tr])
    vocab = set(p.named_steps["tfidf"].vocabulary_)
    from sklearn.feature_extraction.text import CountVectorizer
    from datos import limpiar_lote
    solo_val = set(CountVectorizer(ngram_range=(1, 2)).fit(limpiar_lote(X[va])).vocabulary_) - \
               set(CountVectorizer(ngram_range=(1, 2)).fit(limpiar_lote(X[tr])).vocabulary_)
    assert not (vocab & solo_val)

def test_misma_prediccion_en_dos_ejecuciones(datos):
    df, g = datos; dev, _ = particionar(df, g)
    X = texto_modelo(df.iloc[dev]).values; y = df.Label.iloc[dev].values
    p1 = construir().fit(X, y).predict(X[:50]); p2 = construir().fit(X, y).predict(X[:50])
    assert (p1 == p2).all()
