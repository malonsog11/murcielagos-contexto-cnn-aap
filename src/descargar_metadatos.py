"""Descarga los ficheros de metadatos del dataset de Prat et al. (2017).

Descarga Annotations.csv y FileInfo.csv desde figshare (colección 3666502,
licencia CC0) y guarda un índice con todos los ficheros de la colección
(nombre, tamaño, URL) para poder bajar después solo los zip de audio necesarios.

Uso:
    python src/descargar_metadatos.py
"""
from pathlib import Path
import json

import requests

COLECCION_ID = 3666502
API = "https://api.figshare.com/v2"
RAIZ = Path(__file__).resolve().parents[1]
DIR_META = RAIZ / "data" / "metadata"
CSV_NECESARIOS = {"Annotations.csv", "FileInfo.csv"}


def listar_ficheros_coleccion() -> list[dict]:
    """Devuelve todos los ficheros de todos los artículos de la colección."""
    articulos = requests.get(
        f"{API}/collections/{COLECCION_ID}/articles", params={"page_size": 100}, timeout=60
    ).json()
    ficheros = []
    for art in articulos:
        detalle = requests.get(f"{API}/articles/{art['id']}", timeout=60).json()
        for f in detalle["files"]:
            ficheros.append({
                "articulo": art["title"],
                "nombre": f["name"],
                "tamano_bytes": f["size"],
                "url": f["download_url"],
                "md5": f.get("supplied_md5") or f.get("computed_md5"),
            })
    return ficheros


def descargar(url: str, destino: Path) -> None:
    """Descarga un fichero por streaming (trozos de 1 MB) y lo guarda en destino."""
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(destino, "wb") as fh:
            for trozo in r.iter_content(1 << 20):
                fh.write(trozo)


def main() -> None:
    """Guarda el índice de la colección y descarga Annotations.csv y FileInfo.csv (si no están ya completos)."""
    DIR_META.mkdir(parents=True, exist_ok=True)
    ficheros = listar_ficheros_coleccion()
    (DIR_META / "indice_figshare.json").write_text(json.dumps(ficheros, indent=2))
    total_gb = sum(f["tamano_bytes"] for f in ficheros) / 1e9
    print(f"{len(ficheros)} ficheros en la colección ({total_gb:.1f} GB en total)")

    for f in ficheros:
        if f["nombre"] in CSV_NECESARIOS:
            destino = DIR_META / f["nombre"]
            if destino.exists() and destino.stat().st_size == f["tamano_bytes"]:
                print(f"Ya existe: {f['nombre']}")
                continue
            print(f"Descargando {f['nombre']} ({f['tamano_bytes'] / 1e6:.1f} MB)...")
            descargar(f["url"], destino)
    print(f"Metadatos en {DIR_META}")


if __name__ == "__main__":
    main()
