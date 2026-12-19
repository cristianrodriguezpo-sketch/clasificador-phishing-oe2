"""Ejecuta B2–B3: auditoría del corpus, agrupación y partición sellada.
Uso: python src/auditar.py <ruta_csv> <carpeta_salida>"""
import sys, json, platform
import numpy as np, pandas as pd, sklearn, scipy
sys.path.insert(0, __import__("os").path.dirname(__file__))
from datos import cargar, sha256, texto_modelo, normalizar, grupos_casi_duplicados, URL_RE, SHA256_OFICIAL
from particion import particionar, manifiesto, SEMILLA

csv, out = sys.argv[1], sys.argv[2]
R = {"entorno": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                 "pandas": pd.__version__, "numpy": np.__version__, "scipy": scipy.__version__,
                 "so": platform.platform()}}
h = sha256(csv); R["archivo"] = {"sha256": h, "coincide_con_mendeley": h == SHA256_OFICIAL}
df = cargar(csv)
R["registros"] = len(df); R["columnas"] = df.shape[1]
R["clases"] = df["Label"].value_counts().sort_index().to_dict()
R["asunto_vacio_por_clase"] = df.assign(v=df["subject"].str.strip() == "").groupby("Label")["v"].sum().to_dict()
R["cuerpo_vacio_por_clase"] = df.assign(v=df["body"].str.strip() == "").groupby("Label")["v"].sum().to_dict()
cuerpo_len = df["body"].str.len()
R["longitud_cuerpo"] = {int(k): {"mediana": float(g.median()), "p25": float(g.quantile(.25)), "p75": float(g.quantile(.75)),
                                 "min": int(g.min()), "max": int(g.max())} for k, g in cuerpo_len.groupby(df["Label"])}
R["cuerpo_menor_20_caracteres_por_clase"] = (cuerpo_len < 20).groupby(df["Label"]).sum().to_dict()
# fechas
R["fechas"] = {"parseables": int(df["fecha"].notna().sum()), "min": str(df["fecha"].min().date()), "max": str(df["fecha"].max().date())}
anio = df["fecha"].dt.year
R["por_anio_y_clase"] = {str(int(a)): {int(k): int(v) for k, v in g.value_counts().sort_index().items()} for a, g in df.groupby(anio)["Label"]}
# URLs y adjuntos (metadatos, NO entran al modelo)
R["url_count_media_por_clase"] = df.groupby("Label")["url_count"].mean().round(2).to_dict()
R["proporcion_con_urls_metadato_por_clase"] = (df["url_count"] > 0).groupby(df["Label"]).mean().round(3).to_dict()
R["adjuntos_media_por_clase"] = df.groupby("Label")["attachments_count"].mean().round(3).to_dict()
txt = texto_modelo(df)
R["proporcion_texto_con_url_visible_por_clase"] = txt.str.contains(URL_RE).groupby(df["Label"]).mean().round(3).to_dict()
# idioma (heurística de palabras funcionales)
ES = set("de la que el en y a los se del las un por con no una su para es al lo como más pero sus le ya o este si porque esta usted".split())
EN = set("the and to of you your for is in on this that with please be are we our it as at".split())
def idioma(t):
    w = normalizar(t).split(); es = sum(x in ES for x in w); en = sum(x in EN for x in w)
    return "es" if es >= en else "en"
lang = txt.map(idioma); R["idioma_heuristico"] = lang.value_counts().to_dict()
R["idioma_heuristico_por_clase"] = {int(k): g.value_counts().to_dict() for k, g in lang.groupby(df["Label"])}
# duplicados exactos
norm = txt.map(normalizar)
dup = norm.duplicated(keep=False)
R["duplicados_exactos"] = {"registros_en_grupos_duplicados": int(dup.sum()),
                           "grupos": int(norm[dup].nunique()),
                           "conflictos_de_etiqueta": int(df[dup].groupby(norm[dup])["Label"].nunique().gt(1).sum())}
# casi duplicados
g, jac = grupos_casi_duplicados(txt.tolist(), umbral=0.8, k=5)
tam = pd.Series(g).value_counts()
multi = tam[tam > 1]
conf = pd.DataFrame({"g": g, "y": df["Label"]}).groupby("g")["y"].nunique()
R["casi_duplicados_jaccard_0_8"] = {"grupos_totales": int(len(tam)), "grupos_con_mas_de_un_correo": int(len(multi)),
    "correos_en_grupos_multiples": int(multi.sum()), "grupo_mayor": int(tam.max()),
    "grupos_con_conflicto_de_etiqueta": int((conf > 1).sum()),
    "correos_en_grupos_con_conflicto": int(pd.Series(g).isin(conf[conf > 1].index).sum())}
for u in (0.5, 0.6, 0.7, 0.9):
    gg, _ = grupos_casi_duplicados(txt.tolist(), umbral=u, k=5)
    t2 = pd.Series(gg).value_counts(); R.setdefault("sensibilidad_umbral", {})[str(u)] = {"grupos": int(len(t2)), "grupo_mayor": int(t2.max()), "correos_en_grupos_multiples": int(t2[t2 > 1].sum())}
# partición
dev, test = particionar(df, g)
R["particion"] = {"semilla": SEMILLA, "desarrollo": int(len(dev)), "prueba": int(len(test)),
    "clases_desarrollo": df["Label"].iloc[dev].value_counts().sort_index().to_dict(),
    "clases_prueba": df["Label"].iloc[test].value_counts().sort_index().to_dict(),
    "grupos_compartidos": int(len(set(g[dev]) & set(g[test]))),
    "hash_compartidos": int(len(set(df["hash"].iloc[dev]) & set(df["hash"].iloc[test]))),
    "max_jaccard_entre_particiones": round(float(jac[np.ix_(dev, test)].max()), 4)}
R["particion"]["sha256_manifiesto_desarrollo"] = manifiesto(df, dev, g, "desarrollo", f"{out}/manifiesto_desarrollo.csv")
R["particion"]["sha256_manifiesto_prueba"] = manifiesto(df, test, g, "prueba", f"{out}/manifiesto_prueba_SELLADO.csv")
pd.DataFrame({"hash": df["hash"], "grupo": g}).to_csv(f"{out}/grupos.csv", index=False)
json.dump(R, open(f"{out}/auditoria.json", "w"), ensure_ascii=False, indent=2, default=lambda o: int(o) if isinstance(o, np.integer) else str(o))
print(json.dumps(R, ensure_ascii=False, indent=1, default=lambda o: int(o) if isinstance(o, np.integer) else str(o)))
