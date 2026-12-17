"""Descarga selectiva de los audios de la Opción B, con recorte de la voz y remuestreo.

Para cada anotación de data/metadata/seleccion_opcionB.csv:
  1. Extrae el WAV de dentro del zip remoto de figshare con peticiones HTTP por
     rangos (remotezip), sin descargar el zip entero.
  2. Recorta desde el primer hasta el último segmento de voz (FileInfo.csv)
     dentro del tramo anotado, con un margen de PAD_S segundos a cada lado.
  3. Remuestrea de 250 kHz a 128 kHz (filtro polifásico, ratio 64/125).
  4. Guarda un WAV de 16 bit en data/audio/<FileID>_<StartSample>.wav.

El script es reanudable: los ficheros que ya existen se saltan. Al terminar
escribe data/manifest_opcionB.csv con la ruta, la etiqueta y los segmentos de voz
(en segundos, relativos al recorte).

Uso:
    python src/descargar_audios.py [--limite N] [--hilos 6]
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import csv
import io
import socket
import json
import threading
import time

import numpy as np
import pandas as pd
import soundfile as sf
from remotezip import RemoteZip
from scipy.signal import resample_poly

RAIZ = Path(__file__).resolve().parents[1]
META = RAIZ / "data" / "metadata"
DIR_AUDIO = RAIZ / "data" / "audio"
SR_ORIG, SR_NUEVA = 250_000, 128_000
UP, DOWN = 64, 125              # 250000 * 64 / 125 = 128000
PAD_S = 0.05                    # margen alrededor de la voz (s)
REINTENTOS = 8
PAUSA_429_S = 60                # pausa global si figshare responde 429 (demasiadas peticiones)

socket.setdefaulttimeout(60)  # sin timeout, una conexión colgada bloquea el hilo para siempre

_local = threading.local()
_pausa_lock = threading.Lock()
_pausa_hasta = 0.0


def pausar(segundos: float) -> None:
    """Pide a todos los hilos que esperen (figshare devolvió HTTP 429 por exceso de peticiones)."""
    global _pausa_hasta
    with _pausa_lock:
        if time.time() + segundos > _pausa_hasta:
            _pausa_hasta = time.time() + segundos
            print(f"  429 de figshare: pausa de {segundos:.0f} s", flush=True)


def esperar_pausa() -> None:
    """Bloquea el hilo mientras dure una pausa global por HTTP 429."""
    while (resto := _pausa_hasta - time.time()) > 0:
        time.sleep(min(resto, 5))


def segmentos_voz() -> dict[int, list[tuple[int, int]]]:
    """Lee de FileInfo.csv los tramos (inicio, fin) con voz de cada fichero, en muestras a 250 kHz."""
    segs = {}
    with open(META / "FileInfo.csv", newline="") as fh:
        lector = csv.reader(fh)
        next(lector)
        for r in lector:
            v = [int(x) for x in r[6:] if x.strip()]
            segs[int(r[0])] = list(zip(v[0::2], v[1::2]))
    return segs


def zip_remoto(url: str) -> RemoteZip:
    """Una conexión RemoteZip por hilo y por zip (se reutiliza el índice central)."""
    cache = getattr(_local, "zips", None)
    if cache is None:
        cache = _local.zips = {}
    if url not in cache:
        cache[url] = RemoteZip(url)
    return cache[url]


def procesar(fila, url: str, segs: list[tuple[int, int]]) -> dict:
    """Extrae un WAV de su zip remoto, recorta del primer al último segmento de voz (+50 ms de margen), lo remuestrea a 128 kHz y lo guarda. Devuelve la fila del manifest. Si el audio ya existe, no lo vuelve a descargar."""
    destino = DIR_AUDIO / f"{fila.FileID}_{fila.StartSample}.wav"
    # segmentos de voz dentro del tramo anotado (o todos si ninguno cae dentro)
    dentro = [(s, e) for s, e in segs if e > fila.StartSample and s < fila.EndSample] or segs
    if dentro:
        ini = max(fila.StartSample, min(s for s, _ in dentro) - int(PAD_S * SR_ORIG))
        fin = min(fila.EndSample, max(e for _, e in dentro) + int(PAD_S * SR_ORIG))
    else:
        ini, fin = fila.StartSample, fila.EndSample
    ini = max(ini - 1, 0)  # las muestras del CSV empiezan en 1
    seg_rel = [(round((max(s - 1, ini) - ini) / SR_ORIG, 4), round((min(e, fin) - ini) / SR_ORIG, 4))
               for s, e in dentro]

    if not destino.exists():
        for intento in range(REINTENTOS):
            esperar_pausa()
            try:
                datos = zip_remoto(url).read(fila.FileName)
                break
            except Exception as e:
                _local.zips.pop(url, None)
                if intento == REINTENTOS - 1:
                    raise
                if "429" in repr(e):  # límite de peticiones de figshare: pausa global
                    pausar(PAUSA_429_S * (intento + 1))
                else:
                    time.sleep(2 ** intento)
        audio, sr = sf.read(io.BytesIO(datos), dtype="float32", always_2d=True)
        assert sr == SR_ORIG, f"{fila.FileName}: sr={sr}"
        x = audio[ini:fin, 0]
        y = resample_poly(x, UP, DOWN).astype(np.float32)
        tmp = destino.with_suffix(".tmp")
        sf.write(tmp, np.clip(y, -1, 1), SR_NUEVA, subtype="PCM_16", format="WAV")
        tmp.rename(destino)

    return {
        "ruta": str(destino.relative_to(RAIZ)), "FileID": fila.FileID,
        "StartSample": fila.StartSample, "Etiqueta": fila.Etiqueta,
        "Context": fila.Context, "NombreContexto": fila.NombreContexto,
        "Emitter": fila.Emitter, "Addressee": fila.Addressee,
        "Treatment": fila.Treatment, "Channel": fila.Channel, "RecTime": fila.RecTime,
        "duracion_s": round((fin - ini) / SR_ORIG, 4),
        "segmentos_voz_s": json.dumps(seg_rel),
    }


def main() -> None:
    """Descarga en paralelo todas las llamadas seleccionadas y escribe el manifest."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--limite", type=int, default=None, help="procesar solo N anotaciones (prueba)")
    ap.add_argument("--hilos", type=int, default=6)
    ap.add_argument("--solo-manifest", action="store_true",
                    help="no descargar: generar manifest_parcial.csv con los audios ya presentes")
    args = ap.parse_args()

    DIR_AUDIO.mkdir(parents=True, exist_ok=True)
    sel = pd.read_csv(META / "seleccion_opcionB.csv")
    if args.limite:
        sel = sel.sample(args.limite, random_state=0)
    if args.solo_manifest:
        existe = [(DIR_AUDIO / f"{a}_{b}.wav").exists() for a, b in zip(sel.FileID, sel.StartSample)]
        sel = sel[existe]
    indice = json.loads((META / "indice_figshare.json").read_text())
    urls = {f["nombre"].removesuffix(".zip"): f["url"] for f in indice if f["nombre"].startswith("files")}
    segs = segmentos_voz()

    filas, errores = [], []
    t0 = time.time()
    total = len(sel)
    # ordenar por zip para reutilizar el índice central de cada zip en cada hilo
    sel = sel.sort_values(["Folder", "FileID"])
    with ThreadPoolExecutor(args.hilos) as pool:
        futuros = {pool.submit(procesar, f, urls[f.Folder], segs[f.FileID]): f
                   for f in sel.itertuples(index=False)}
        for i, fut in enumerate(as_completed(futuros), 1):
            f = futuros[fut]
            try:
                filas.append(fut.result())
            except Exception as e:
                errores.append({"FileID": f.FileID, "FileName": f.FileName, "error": repr(e)})
            if i % 200 == 0 or i == total:
                v = i / (time.time() - t0)
                print(f"{i}/{total}  {v:.1f} fich/s  ETA {(total - i) / v / 60:.0f} min  errores={len(errores)}",
                      flush=True)

    nombre = ("manifest_parcial.csv" if args.solo_manifest else
              "manifest_prueba.csv" if args.limite else "manifest_opcionB.csv")
    pd.DataFrame(filas).sort_values(["Treatment", "FileID"]).to_csv(RAIZ / "data" / nombre, index=False)
    if errores:
        pd.DataFrame(errores).to_csv(RAIZ / "data" / "errores_descarga.csv", index=False)
    print(f"Hecho: {len(filas)} OK, {len(errores)} errores, {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
