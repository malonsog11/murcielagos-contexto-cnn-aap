"""Descarga los pesos de ImageNet de EfficientNet-B0 (para el Dataset de Kaggle “pesos-imagenet”).

El notebook de Kaggle se ejecuta sin Internet, así que los pesos preentrenados se suben una vez como Dataset.
Genera pesos_imagenet/efficientnet_b0.safetensors (timm: efficientnet_b0.ra_in1k).

Uso:
    python src/descargar_pesos.py
"""
from pathlib import Path

import safetensors.torch as st
import timm

DESTINO = Path(__file__).resolve().parents[1] / "pesos_imagenet"


def main() -> None:
    """Descarga los pesos con timm y los guarda en formato safetensors."""
    DESTINO.mkdir(exist_ok=True)
    for arq in ["efficientnet_b0"]:
        modelo = timm.create_model(arq, pretrained=True)
        ruta = DESTINO / f"{arq}.safetensors"
        st.save_file({k: v.contiguous() for k, v in modelo.state_dict().items()}, str(ruta))
        print(f"{arq} ({modelo.pretrained_cfg['hf_hub_id']}) -> {ruta}")


if __name__ == "__main__":
    main()
