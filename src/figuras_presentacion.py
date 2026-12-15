"""Figuras con el estilo visual de la presentación (fondo nocturno).

Genera en presentacion/figuras/:
  contextos.png        barras de anotaciones por contexto (escala log)
  hora.png             hora del día de las vocalizaciones por contexto
  espectrogramas.png   un espectrograma real por cada uno de los 10 contextos
  onda_espectro.png    una llamada: forma de onda y su espectrograma
  banda_portada.png    tira de espectrogramas para la portada

Uso:
    python src/figuras_presentacion.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import stft

RAIZ = Path(__file__).resolve().parents[1]
OUT = RAIZ / "presentacion" / "figuras"
# modo claro (proyector de clase)
FONDO, PANEL, TEXTO, SUAVE = "#F6F2EA", "#FFFDF8", "#14213D", "#4A5568"
AMBAR, AZUL, GRIS = "#C9801F", "#2F6DB5", "#9AA5B4"
CLASES = ["Separation", "Biting", "Feeding", "Fighting", "Grooming",
          "Isolation", "Kissing", "Mating protest", "Threat-like", "Sleeping"]
ES = {"Separation": "Separación", "Biting": "Mordisco", "Feeding": "Comida",
      "Fighting": "Pelea", "Grooming": "Acicalado", "Isolation": "Aislamiento (crías)",
      "Kissing": "Beso", "Mating protest": "Protesta de apareamiento",
      "Threat-like": "Amenaza", "Sleeping": "Durmiendo", "General": "General",
      "Unknown": "Desconocido", "Landing": "Aterrizaje"}

plt.rcParams.update({
    "figure.facecolor": FONDO, "axes.facecolor": FONDO, "savefig.facecolor": FONDO,
    "axes.edgecolor": GRIS, "axes.labelcolor": SUAVE, "xtick.color": SUAVE, "ytick.color": SUAVE,
    "text.color": TEXTO, "font.size": 15, "axes.spines.top": False, "axes.spines.right": False,
    "font.family": "DejaVu Sans", "savefig.bbox": "tight", "savefig.dpi": 150,
})


def contextos(ann):
    c = ann["Context"].map({0: "Unknown", 1: "Separation", 2: "Biting", 3: "Feeding", 4: "Fighting",
                            5: "Grooming", 6: "Isolation", 7: "Kissing", 8: "Landing",
                            9: "Mating protest", 10: "Threat-like", 11: "General",
                            12: "Sleeping"}).value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(10, 6.4))
    col = [AMBAR if k in CLASES else GRIS for k in c.index]
    ax.barh([ES[k] for k in c.index], c.values, color=col, height=0.7)
    ax.set_xscale("log")
    ax.set_xlabel("Nº de vocalizaciones anotadas (escala logarítmica)")
    for i, v in enumerate(c.values):
        ax.text(v * 1.1, i, f"{v:,}".replace(",", "."), va="center", fontsize=12, color=SUAVE)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRIS, alpha=0.25)
    fig.savefig(OUT / "contextos.png")
    plt.close(fig)


def hora(ann, info):
    d = ann.merge(info[["FileID", "RecTime"]], on="FileID")
    d["hora"] = pd.to_datetime(d["RecTime"]).dt.hour
    fig, ax = plt.subplots(figsize=(11, 5.6))
    for k, nombre, col in [(3, "Comida", AMBAR), (9, "Protesta de apareamiento", AZUL),
                           (4, "Pelea", "#8A4FB0"), (12, "Durmiendo", GRIS)]:
        h = d.loc[d["Context"] == k, "hora"].value_counts(normalize=True).reindex(range(24), fill_value=0)
        ax.plot(h.index, h.values * 100, lw=3, color=col, label=nombre, marker="o", ms=4)
    ax.axvspan(18, 23.5, color=AMBAR, alpha=0.10)
    ax.axvspan(3.5, 6.5, color=AZUL, alpha=0.10)
    ax.set_xticks(range(0, 24, 3), [f"{h}:00" for h in range(0, 24, 3)])
    ax.set_xlim(-0.5, 23.5)
    ax.set_ylabel("% de las llamadas de ese contexto")
    ax.grid(color=GRIS, alpha=0.2)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, fontsize=13)
    fig.savefig(OUT / "hora.png")
    plt.close(fig)


def espec(x, sr=128_000):
    f, t, Z = stft(x, sr, nperseg=2048, noverlap=2048 - 256)
    S = 10 * np.log10(np.abs(Z) ** 2 + 1e-12)
    S = np.maximum(S, S.max() - 70)
    m = (f >= 2000) & (f <= 64000)
    return f[m] / 1000, t, S[m]


def espectrogramas(man):
    fig, axs = plt.subplots(2, 5, figsize=(20, 7.2))
    rng = np.random.default_rng(3)
    for ax, c in zip(axs.flat, CLASES):
        cand = man[(man.NombreContexto == c) & (man.duracion_s.between(0.35, 1.0))]
        if cand.empty:
            cand = man[man.NombreContexto == c]
        fila = cand.iloc[rng.integers(len(cand))]
        x, sr = sf.read(RAIZ / fila.ruta, dtype="float32")
        x = x[: int(0.8 * sr)]
        f, t, S = espec(x, sr)
        ax.set_facecolor("#000004")
        ax.pcolormesh(t, f, S, cmap="magma", shading="auto", rasterized=True)
        ax.set_title(ES[c], fontsize=16, color=TEXTO, pad=8)
        ax.set_xlim(0, 0.8)
        ax.set_xticks([0, 0.4, 0.8], ["0", "0,4", "0,8 s"], fontsize=11)
        ax.set_yticks([10, 30, 60], ["10", "30", "60 kHz"], fontsize=11)
        for s in ax.spines.values():
            s.set_visible(False)
    plt.tight_layout(w_pad=1.2, h_pad=1.6)
    fig.savefig(OUT / "espectrogramas.png")
    plt.close(fig)


def onda_espectro(man):
    fila = man[(man.NombreContexto == "Fighting") & man.duracion_s.between(0.5, 0.9)].iloc[0]
    x, sr = sf.read(RAIZ / fila.ruta, dtype="float32")
    t = np.arange(len(x)) / sr
    fig, axs = plt.subplots(2, 1, figsize=(11, 7), sharex=True, gridspec_kw=dict(height_ratios=[1, 1.6]))
    axs[0].plot(t, x, color=AZUL, lw=0.4)
    axs[0].set_yticks([])
    axs[0].set_title("Onda: 128.000 muestras por segundo", fontsize=15, loc="left", color=SUAVE)
    f, ts, S = espec(x, sr)
    axs[1].pcolormesh(ts, f, S, cmap="magma", shading="auto", rasterized=True)
    axs[1].set_ylabel("kHz")
    axs[1].set_xlabel("tiempo (s)")
    axs[1].set_title("Espectrograma: frecuencia × tiempo → una imagen", fontsize=15, loc="left", color=SUAVE)
    for a in axs:
        for s in a.spines.values():
            s.set_visible(False)
    plt.tight_layout()
    fig.savefig(OUT / "onda_espectro.png")
    plt.close(fig)


def banda(man):
    """Tira de espectrogramas concatenados (un fragmento por contexto) para la portada."""
    rng = np.random.default_rng(7)
    trozos = []
    for c in CLASES:
        cand = man[(man.NombreContexto == c) & (man.duracion_s > 0.3)]
        fila = cand.iloc[rng.integers(len(cand))]
        x, sr = sf.read(RAIZ / fila.ruta, dtype="float32")
        trozos += [x[: int(0.45 * sr)] / (np.abs(x).max() + 1e-6), np.zeros(int(0.03 * sr), np.float32)]
    f, t, S = espec(np.concatenate(trozos))
    fig = plt.figure(figsize=(19.2, 4.3))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.pcolormesh(t, f, S, cmap="magma", shading="auto", rasterized=True)
    ax.set_axis_off()
    fig.savefig(OUT / "banda_portada.png", bbox_inches=None, pad_inches=0, dpi=100)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ann = pd.read_csv(RAIZ / "data/metadata/Annotations.csv")
    import csv
    with open(RAIZ / "data/metadata/FileInfo.csv", newline="") as fh:
        r = csv.reader(fh); next(r)
        info = pd.DataFrame([(int(x[0]), x[5]) for x in r], columns=["FileID", "RecTime"])
    contextos(ann)
    hora(ann, info)
    man = pd.read_csv(RAIZ / "data/manifest_opcionB.csv")
    espectrogramas(man)
    onda_espectro(man)
    banda(man)
    print("Figuras en", OUT)


if __name__ == "__main__":
    main()
