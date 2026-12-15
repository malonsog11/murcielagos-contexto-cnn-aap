"""Descarga los pesos de ImageNet de los backbones usados (para el Dataset de Kaggle «pesos-imagenet»).

El notebook de Kaggle se ejecuta sin Internet, así que los pesos preentrenados se suben una vez como Dataset.
Genera pesos_imagenet/{efficientnet_b0,resnet18}.safetensors (timm: efficientnet_b0.ra_in1k, resnet18.a1_in1k).

Uso:
    python src/descargar_pesos.py
"""
from pathlib import Path

import safetensors.torch as st
import timm

DESTINO = Path(__file__).resolve().parents[1] / "pesos_imagenet"


def main() -> None:
    DESTINO.mkdir(exist_ok=True)
    for arq in ["efficientnet_b0", "resnet18"]:
        modelo = timm.create_model(arq, pretrained=True)
        ruta = DESTINO / f"{arq}.safetensors"
        st.save_file({k: v.contiguous() for k, v in modelo.state_dict().items()}, str(ruta))
        print(f"{arq} ({modelo.pretrained_cfg['hf_hub_id']}) -> {ruta}")


if __name__ == "__main__":
    main()
