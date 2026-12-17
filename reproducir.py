"""Reproduce el proyecto completo con un solo comando: datos → pesos → entrenamiento → resultados.

    python reproducir.py                  # prepara los datos, entrena la CNN (E3) y calcula el baseline (E0)
    python reproducir.py --prueba         # prueba rápida de todo el flujo (unos minutos, sin GPU)

Cada paso se salta si ya está hecho y todos se pueden interrumpir y relanzar: la descarga continúa donde se quedó y
el entrenamiento retoma desde la última época guardada. Los resultados quedan en resultados/entrenamiento/E3/ y E0/.

Tiempos aproximados: preparación de datos ~1,5 h (una sola vez, limitada por figshare); E3 ~1 h con GPU, ~10 h en CPU.
"""
import argparse
import importlib.util
import os
import subprocess
import sys
import time
from pathlib import Path

IMPORTS = ["pandas", "numpy", "scipy", "matplotlib", "seaborn", "requests", "remotezip", "soundfile",
                "torch", "torchaudio", "timm", "sklearn", "safetensors"]
RAIZ = Path(__file__).resolve().parent
N_PRUEBA = 600  # llamadas descargadas en modo --prueba


def paso(titulo: str) -> None:
    """Imprime un encabezado visible para separar los pasos en la salida."""
    print(f"\n{'=' * 80}\n{titulo}\n{'=' * 80}", flush=True)


def ejecutar(script: str, *args: str, env: dict | None = None) -> None:
    """Ejecuta un script de src/ con el mismo intérprete; detiene el flujo si falla."""
    cmd = [sys.executable, str(RAIZ / "src" / script), *args]
    print("$", " ".join(cmd[1:]), flush=True)
    subprocess.run(cmd, check=True, cwd=RAIZ, env={**os.environ, **(env or {})})


def comprobar_dependencias() -> None:
    """Instala requirements.txt si falta alguno de los módulos necesarios."""
    faltan = [m for m in IMPORTS if importlib.util.find_spec(m) is None]
    if faltan:
        paso(f"Instalando dependencias (faltan: {', '.join(faltan)})")
        subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(RAIZ / "requirements.txt")], check=True)


def audios_completos() -> bool:
    """Indica si ya existen en disco todos los audios listados en el manifest."""
    import pandas as pd
    manifest = RAIZ / "data" / "manifest_opcionB.csv"
    if not manifest.exists():
        return False
    rutas = pd.read_csv(manifest, usecols=["ruta"]).ruta
    return all((RAIZ / r).exists() for r in rutas)


def preparar_datos(prueba: bool) -> None:
    """Pasos 1–3: metadatos, análisis exploratorio con selección de llamadas y descarga de audios. Cada paso se salta si ya está hecho; con prueba=True solo se descargan unas pocas llamadas."""
    meta = RAIZ / "data" / "metadata"
    paso("1/4 · Metadatos del dataset (figshare)")
    if (meta / "Annotations.csv").exists() and (meta / "FileInfo.csv").exists():
        print("Ya descargados.")
    else:
        ejecutar("descargar_metadatos.py")

    paso("2/4 · Análisis exploratorio y selección de las 34.800 llamadas")
    if (meta / "seleccion_opcionB.csv").exists():
        print("Ya hecho.")
    else:
        ejecutar("eda.py")

    paso("3/4 · Descarga selectiva, recorte y remuestreo de los audios")
    if audios_completos():
        print("Todos los audios ya están en data/audio/.")
    elif prueba:
        ejecutar("descargar_audios.py", "--limite", str(N_PRUEBA))
    else:
        print("Unas 1,5 h la primera vez. Si se interrumpe, al relanzar continúa donde se quedó.")
        ejecutar("descargar_audios.py")


def descargar_pesos() -> None:
    """Paso 4: pesos de ImageNet para EfficientNet-B0 (necesarios para entrenar sin Internet)."""
    paso("4/4 · Pesos de ImageNet (EfficientNet-B0)")
    destino = RAIZ / "pesos_imagenet"
    if all((destino / f"{a}.safetensors").exists() for a in ["efficientnet_b0"]):
        print("Ya descargados.")
    else:
        ejecutar("descargar_pesos.py")


def entrenar(prueba: bool) -> None:
    """Entrena y evalúa E3 (y calcula el baseline E0) ejecutando src/entrenar.py."""
    import torch
    if not torch.cuda.is_available() and not prueba:
        print("\nAVISO: no hay GPU. El entrenamiento tardará unas 10 h en CPU (con GPU, ~1 h).")
    paso("Entrenamiento y evaluación: E3 y E0" + (" (prueba rápida)" if prueba else ""))
    t = time.time()
    env = {"MURCIELAGOS_REPO": str(RAIZ), "MPLBACKEND": "Agg"}
    if prueba:
        env["MURCIELAGOS_PRUEBA"] = "1"
    ejecutar("entrenar.py", env=env)
    print(f"Terminado en {(time.time() - t) / 60:.0f} min → resultados/entrenamiento/")


def main() -> None:
    """Lee los argumentos y ejecuta el flujo completo en orden."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prueba", action="store_true", help="prueba rápida del flujo completo")
    ap.add_argument("--solo-datos", action="store_true", help="preparar datos y pesos sin entrenar")
    args = ap.parse_args()

    comprobar_dependencias()
    preparar_datos(args.prueba)
    descargar_pesos()
    if not args.solo_datos:
        entrenar(args.prueba)
    print("\nListo.")


if __name__ == "__main__":
    main()
