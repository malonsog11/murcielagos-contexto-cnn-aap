"""Reproduce el proyecto completo con un solo comando: datos → pesos → entrenamiento → resultados.

    python reproducir.py                  # prepara los datos y entrena el modelo principal (E3, incluye el baseline E0)
    python reproducir.py --exp E1 E2      # entrena los experimentos indicados
    python reproducir.py --todos          # entrena todos los experimentos (E1–E7)
    python reproducir.py --prueba         # prueba rápida de todo el flujo (unos minutos, sin GPU)

Cada paso se salta si ya está hecho y todos se pueden interrumpir y relanzar: la descarga continúa donde se quedó y
el entrenamiento retoma desde la última época guardada. Los resultados quedan en resultados/entrenamiento/<EXP>/.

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
                "torch", "torchaudio", "timm", "sklearn", "umap", "safetensors"]
RAIZ = Path(__file__).resolve().parent
EXPERIMENTOS = ["E1", "E2", "E3", "E4a", "E4b", "E5", "E6", "E7"]
N_PRUEBA = 600  # llamadas descargadas en modo --prueba


def paso(titulo: str) -> None:
    print(f"\n{'=' * 80}\n{titulo}\n{'=' * 80}", flush=True)


def ejecutar(script: str, *args: str, env: dict | None = None) -> None:
    cmd = [sys.executable, str(RAIZ / "src" / script), *args]
    print("$", " ".join(cmd[1:]), flush=True)
    subprocess.run(cmd, check=True, cwd=RAIZ, env={**os.environ, **(env or {})})


def comprobar_dependencias() -> None:
    faltan = [m for m in IMPORTS if importlib.util.find_spec(m) is None]
    if faltan:
        paso(f"Instalando dependencias (faltan: {', '.join(faltan)})")
        subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(RAIZ / "requirements.txt")], check=True)


def audios_completos() -> bool:
    import pandas as pd
    manifest = RAIZ / "data" / "manifest_opcionB.csv"
    if not manifest.exists():
        return False
    rutas = pd.read_csv(manifest, usecols=["ruta"]).ruta
    return all((RAIZ / r).exists() for r in rutas)


def preparar_datos(prueba: bool) -> None:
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
    paso("4/4 · Pesos de ImageNet (EfficientNet-B0 y ResNet-18)")
    destino = RAIZ / "pesos_imagenet"
    if all((destino / f"{a}.safetensors").exists() for a in ["efficientnet_b0", "resnet18"]):
        print("Ya descargados.")
    else:
        ejecutar("descargar_pesos.py")


def entrenar(experimentos: list[str], prueba: bool) -> None:
    import torch
    if not torch.cuda.is_available() and not prueba:
        print("\nAVISO: no hay GPU. Cada experimento tardará unas 10 h en CPU (con GPU, ~1 h).")
    for exp in experimentos:
        paso(f"Entrenamiento y evaluación: {exp}" + (" (prueba rápida)" if prueba else ""))
        t = time.time()
        env = {"MURCIELAGOS_REPO": str(RAIZ), "MURCIELAGOS_EXP": exp, "MPLBACKEND": "Agg"}
        if prueba:
            env["MURCIELAGOS_PRUEBA"] = "1"
        ejecutar("entrenar.py", env=env)
        print(f"{exp} terminado en {(time.time() - t) / 60:.0f} min → resultados/entrenamiento/{exp}/")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    grupo = ap.add_mutually_exclusive_group()
    grupo.add_argument("--exp", nargs="+", choices=EXPERIMENTOS, default=["E3"], help="experimentos a entrenar")
    grupo.add_argument("--todos", action="store_true", help="entrenar E1–E7")
    ap.add_argument("--prueba", action="store_true", help="prueba rápida del flujo completo")
    ap.add_argument("--solo-datos", action="store_true", help="preparar datos y pesos sin entrenar")
    args = ap.parse_args()

    comprobar_dependencias()
    preparar_datos(args.prueba)
    descargar_pesos()
    if not args.solo_datos:
        entrenar(EXPERIMENTOS if args.todos else args.exp, args.prueba)
    print("\nListo.")


if __name__ == "__main__":
    main()
