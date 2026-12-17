"""Empaqueta los audios recortados y el manifest en un zip para subirlo como Dataset de Kaggle.

Genera data/murcielagos_datos.zip con:
    data/manifest_opcionB.csv
    data/audio/*.wav
Los WAV ya están comprimidos poco, así que se guardan sin compresión (ZIP_STORED),
lo que hace la descompresión en Kaggle muy rápida.

Uso:
    python src/empaquetar_datos.py
Después subir data/murcielagos_datos.zip a Kaggle como Dataset privado (Murcielagos).
"""
from pathlib import Path
import zipfile

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
MANIFEST = RAIZ / "data" / "manifest_opcionB.csv"
DESTINO = RAIZ / "data" / "murcielagos_datos.zip"


def main() -> None:
    """Comprueba que estén todos los audios y crea un zip sin compresión (los WAV apenas se comprimen)."""
    m = pd.read_csv(MANIFEST)
    faltan = [r for r in m.ruta if not (RAIZ / r).exists()]
    if faltan:
        raise SystemExit(f"Faltan {len(faltan)} audios del manifest (p. ej. {faltan[0]})")
    with zipfile.ZipFile(DESTINO, "w", compression=zipfile.ZIP_STORED) as z:
        z.write(MANIFEST, "data/manifest_opcionB.csv")
        for r in m.ruta:
            z.write(RAIZ / r, r)
    print(f"{DESTINO} ({DESTINO.stat().st_size / 1e9:.2f} GB, {len(m)} audios)")


if __name__ == "__main__":
    main()
