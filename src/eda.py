"""Análisis exploratorio (EDA) de las anotaciones del dataset de murciélagos.

Lee data/metadata/{Annotations,FileInfo}.csv y genera:
  - figuras/eda/*.png            figuras del análisis exploratorio
  - resultados/eda_resumen.json  cifras clave
  - data/metadata/seleccion_opcionB.csv  anotaciones de las 10 clases elegidas
    (con Sleeping submuestreado), listas para descargar los audios necesarios

Uso:
    python src/eda.py
"""
from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
META = RAIZ / "data" / "metadata"
FIG = RAIZ / "figuras" / "eda"
RES = RAIZ / "resultados"
SR = 250_000  # frecuencia de muestreo original (Hz)
SEMILLA = 42
MAX_SLEEPING = 8000

CONTEXTOS = {
    0: "Unknown", 1: "Separation", 2: "Biting", 3: "Feeding", 4: "Fighting",
    5: "Grooming", 6: "Isolation", 7: "Kissing", 8: "Landing",
    9: "Mating protest", 10: "Threat-like", 11: "General", 12: "Sleeping",
}
CLASES_B = [1, 2, 3, 4, 5, 6, 7, 9, 10, 12]  # Opción B (10 contextos)
AGRESIVOS = [3, 4, 9, 12]                    # subconjunto comparable con Prat et al. 2016

AZUL, GRIS, NARANJA = "#2f6db5", "#b8bec6", "#d9822b"
plt.rcParams.update({
    "figure.dpi": 130, "savefig.bbox": "tight", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "font.size": 10,
})


def leer_fileinfo() -> pd.DataFrame:
    """FileInfo.csv tiene un número variable de pares (inicio, fin) de voz por fila."""
    filas = []
    with open(META / "FileInfo.csv", newline="") as fh:
        lector = csv.reader(fh)
        next(lector)
        for r in lector:
            seg = [int(x) for x in r[6:] if x.strip()]
            pares = list(zip(seg[0::2], seg[1::2]))
            filas.append({
                "FileID": int(r[0]), "Treatment": int(r[1]), "FileName": r[2],
                "Folder": r[3], "Channel": r[4], "RecTime": r[5],
                "n_segmentos_voz": len(pares),
                "voz_seg": sum(e - s for s, e in pares) / SR,
            })
    df = pd.DataFrame(filas)
    df["RecTime"] = pd.to_datetime(df["RecTime"])
    return df


def guardar(fig, nombre):
    """Guarda la figura en figuras/eda/ y la cierra para liberar memoria."""
    fig.savefig(FIG / nombre)
    plt.close(fig)


def main() -> None:
    """Análisis exploratorio completo: cifras generales, figuras 01–06, resumen JSON y selección de las 34.800 llamadas (opción B, Sleeping submuestreado con semilla 42)."""
    FIG.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEMILLA)

    ann = pd.read_csv(META / "Annotations.csv")
    ann.columns = ["FileID", "Emitter", "Addressee", "Context", "EmPre", "AdPre",
                   "EmPost", "AdPost", "StartSample", "EndSample"]
    info = leer_fileinfo()
    df = ann.merge(info, on="FileID", how="left", validate="many_to_one")
    df["dur_seg"] = (df["EndSample"] - df["StartSample"]) / SR
    df["NombreContexto"] = df["Context"].map(CONTEXTOS)
    assert df["Folder"].notna().all(), "Hay anotaciones sin fichero en FileInfo"

    res = {
        "n_ficheros_audio": int(len(info)),
        "n_anotaciones": int(len(ann)),
        "n_ficheros_anotados": int(ann["FileID"].nunique()),
        "ficheros_con_varias_anotaciones": int((ann["FileID"].value_counts() > 1).sum()),
        "duracion_total_audio_h": round(float(info["voz_seg"].sum() / 3600), 2),
    }

    # 1) Distribución de los 13 contextos
    conteo = df["Context"].value_counts().reindex(CONTEXTOS.keys(), fill_value=0)
    res["conteo_contextos"] = {CONTEXTOS[k]: int(v) for k, v in conteo.items()}
    orden = conteo.sort_values()
    fig, ax = plt.subplots(figsize=(7, 4.5))
    colores = [AZUL if k in CLASES_B else GRIS for k in orden.index]
    ax.barh([CONTEXTOS[k] for k in orden.index], orden.values, color=colores)
    ax.set_xscale("log")
    ax.set_xlabel("Nº de anotaciones (escala log)")
    ax.set_title("Anotaciones por contexto (azul: las 10 clases elegidas)")
    for i, v in enumerate(orden.values):
        ax.text(v * 1.08, i, f"{v:,}".replace(",", "."), va="center", fontsize=8)
    guardar(fig, "01_contextos.png")

    # 2) Filtrado Opción B
    b = df[df["Context"].isin(CLASES_B)].copy()
    res["opcionB_total"] = int(len(b))
    res["opcionB_ratio_desbalance"] = round(
        float(b["Context"].value_counts().max() / b["Context"].value_counts().min()), 1)

    # 3) Duración de las vocalizaciones por contexto
    fig, ax = plt.subplots(figsize=(8, 4.5))
    datos = [b.loc[b["Context"] == k, "dur_seg"].clip(upper=10) for k in CLASES_B]
    ax.boxplot(datos, tick_labels=[CONTEXTOS[k] for k in CLASES_B], showfliers=False,
               patch_artist=True, boxprops=dict(facecolor=AZUL, alpha=0.6),
               medianprops=dict(color="black"))
    ax.set_ylabel("Duración del tramo anotado (s)")
    ax.set_title("Duración de las vocalizaciones por contexto")
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    guardar(fig, "02_duracion_por_contexto.png")
    res["duracion_seg_percentiles_opcionB"] = {
        p: round(float(b["dur_seg"].quantile(q)), 2)
        for p, q in [("p5", .05), ("p50", .5), ("p95", .95), ("max", 1)]}

    # 4) Emisores
    emisor_valido = b["Emitter"] > 0
    res["opcionB_emisor_conocido"] = int(emisor_valido.sum())
    res["opcionB_emisor_ambiguo_negativo"] = int((b["Emitter"] < 0).sum())
    res["opcionB_emisor_desconocido_0"] = int((b["Emitter"] == 0).sum())
    em = b.loc[emisor_valido, "Emitter"].value_counts()
    res["emisores_con_500_o_mas"] = int((em >= 500).sum())
    res["anotaciones_de_emisores_500"] = int(em[em >= 500].sum())
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(em.index.astype(str), em.values,
           color=[AZUL if v >= 500 else GRIS for v in em.values])
    ax.axhline(500, color=NARANJA, ls="--", lw=1, label="Umbral 500")
    ax.set_xlabel("ID del murciélago emisor")
    ax.set_ylabel("Nº de anotaciones")
    ax.set_title("Vocalizaciones por emisor (10 contextos, emisor conocido)")
    ax.legend()
    plt.setp(ax.get_xticklabels(), rotation=90, fontsize=7)
    guardar(fig, "03_emisores.png")

    # 5) Contexto x emisor (emisores principales)
    top = em[em >= 500].index
    tabla = pd.crosstab(b.loc[b["Emitter"].isin(top), "Emitter"],
                        b.loc[b["Emitter"].isin(top), "NombreContexto"])
    tabla = tabla.reindex(columns=[CONTEXTOS[k] for k in CLASES_B], fill_value=0)
    frac = tabla.div(tabla.sum(axis=1), axis=0)
    fig, ax = plt.subplots(figsize=(8, 0.3 * len(tabla) + 1.5))
    im = ax.imshow(frac.values, cmap="Blues", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(frac.columns)), frac.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(frac.index)), frac.index)
    ax.set_ylabel("Emisor")
    ax.set_title("Proporción de contextos por emisor (emisores con ≥500)")
    fig.colorbar(im, ax=ax, label="Fracción de sus vocalizaciones")
    guardar(fig, "04_contexto_por_emisor.png")

    # 6) Contexto por tratamiento (grupo), base para el split por grupos
    ct = pd.crosstab(b["Treatment"], b["NombreContexto"]).reindex(
        columns=[CONTEXTOS[k] for k in CLASES_B], fill_value=0)
    ct.to_csv(RES / "eda_contexto_por_tratamiento.csv")
    res["clases_presentes_en_n_tratamientos"] = {c: int((ct[c] > 0).sum()) for c in ct.columns}
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(np.log10(ct.values + 1), cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(ct.columns)), ct.columns, rotation=35, ha="right")
    ax.set_yticks(range(len(ct.index)), ct.index)
    ax.set_ylabel("Tratamiento (grupo de grabación)")
    ax.set_title("Anotaciones por tratamiento y contexto (log10)")
    fig.colorbar(im, ax=ax, label="log10(n + 1)")
    guardar(fig, "05_contexto_por_tratamiento.png")

    # 7) Hora del día por contexto
    b["hora"] = b["RecTime"].dt.hour
    fig, ax = plt.subplots(figsize=(8, 4))
    for k, color in zip([12, 3, 4, 9], [AZUL, NARANJA, "#4a9a5b", "#8c5bb5"]):
        h = b.loc[b["Context"] == k, "hora"].value_counts(normalize=True).sort_index()
        ax.plot(h.index, h.values, marker="o", ms=3, label=CONTEXTOS[k], color=color)
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlabel("Hora del día")
    ax.set_ylabel("Fracción de las vocalizaciones del contexto")
    ax.set_title("¿Cuándo discuten? Hora de las vocalizaciones por contexto")
    ax.legend()
    guardar(fig, "06_hora_por_contexto.png")

    # 8) Selección final: submuestrear Sleeping y calcular qué zip hacen falta
    dormir = b[b["Context"] == 12]
    if len(dormir) > MAX_SLEEPING:
        quitar = dormir.sample(len(dormir) - MAX_SLEEPING, random_state=SEMILLA).index
        sel = b.drop(quitar)
    else:
        sel = b
    sel = sel.copy()
    sel["Etiqueta"] = sel["Context"].map({k: i for i, k in enumerate(CLASES_B)})
    sel.drop(columns=["hora"]).to_csv(META / "seleccion_opcionB.csv", index=False)
    res["seleccion_final"] = {CONTEXTOS[k]: int(v)
                              for k, v in sel["Context"].value_counts().reindex(CLASES_B).items()}
    res["seleccion_final_total"] = int(len(sel))

    indice = json.loads((META / "indice_figshare.json").read_text())
    tam = {f["nombre"].removesuffix(".zip"): f["tamano_bytes"] for f in indice
           if f["nombre"].startswith("files")}
    por_zip = sel.groupby("Folder").size().sort_values(ascending=False)
    res["zip_necesarios"] = {z: {"anotaciones": int(n), "GB": round(tam.get(z, 0) / 1e9, 2)}
                             for z, n in por_zip.items()}
    res["zip_necesarios_GB_total"] = round(sum(tam.get(z, 0) for z in por_zip.index) / 1e9, 1)

    (RES / "eda_resumen.json").write_text(json.dumps(res, indent=2, ensure_ascii=False))
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
