# ¿De qué hablan los murciélagos?

**Clasificación del contexto social y del emisor de vocalizaciones de murciélago con una CNN sobre espectrogramas**

Manuel Alonso González · David de Miguel Palomino
Máster · Aprendizaje Profundo (AAP) · Práctica final, 2.ª parte

---

## Resumen

A partir solo del sonido, una red neuronal convolucional predice **en qué situación social** emite un murciélago
egipcio de la fruta (*Rousettus aegyptiacus*) su llamada (10 contextos: pelea, comida, apareamiento, aislamiento…)
y **qué individuo** la emite (13 murciélagos).

- **Datos:** 34.800 vocalizaciones anotadas de Prat et al. (2017), grabadas a 250 kHz (CC0).
- **Entrada:** espectrograma log-Mel de 1 s (1 × 128 × 500), calculado en GPU.
- **Modelo:** EfficientNet-B0 preentrenada en ImageNet (fine-tuning en dos fases), con dos cabezas: contexto y emisor.
- **Evaluación:** F1 macro y balanced accuracy en un test separado por grupos (colonia + día + hora), frente a un
  baseline clásico (MFCC + Random Forest), una ResNet-18 y el resultado publicado (MFCC + GMM, 61 % en 4 contextos).

## Resultados

Test (6.958 llamadas de grupos colonia + día + hora no vistos en entrenamiento):

| Modelo | F1 macro | Balanced acc. (10 clases) | BA 4 contextos agresivos | Emisor BA |
|---|---|---|---|---|
| Azar | 0,10 | 10 % | 25 % | 7,7 % (13) |
| Prat et al. 2016 · MFCC + GMM (publicado) | — | — | 61 % | 71 % (7) · 56 % (15) |
| E0 · MFCC + Random Forest (mismo split) | 0,397 | 39,3 % | — | — |
| **E3 · EfficientNet-B0 multitarea** | **0,530** | **52,9 %** | **71,2 %** | **69,8 % (13)** · top-3: 88,5 % |

- En los 4 contextos agresivos que usó el trabajo de referencia, la CNN alcanza un **71,2 %** frente al **61 %** publicado.
  La comparación es orientativa: ellos usaron 7 hembras y otro esquema de clases.
- Identificación del emisor entre 13 individuos: **69,8 %** (azar 7,7 %), frente al 56 % publicado con 15 individuos.
- Contextos más fáciles: *Isolation* (crías, 0,96), *Separation* (0,92), *Fighting* (0,72) y *Feeding* (0,69). Los más
  difíciles: *Grooming*, *Kissing* y *Biting*, que la red confunde con *Sleeping*, y *Threat-like*, que confunde con
  *Fighting* ([matriz de confusión](resultados/entrenamiento/E3/matriz_confusion.png)).
- Entrenamiento: early stopping en la época 24; el mejor modelo en validación es el de la época 18
  ([curvas](resultados/entrenamiento/E3/curvas.png)).

Resultados de cada experimento: [`resultados/entrenamiento/`](resultados/entrenamiento/) (métricas, curvas, matriz de
confusión, Grad-CAM y modelo).

## Presentación

- **Diapositivas:** *[enlace o PDF exportado: `presentacion/presentacion.pdf`]*
- **Código fuente de las diapositivas:** [`presentacion/deck/`](presentacion/deck/). Figuras: [`presentacion/figuras/`](presentacion/figuras/), generadas con `src/figuras_presentacion.py`.

## Reproducir

Requisitos: Python 3.12 (probado; 3.11 o superior) y ~10 GB de disco. Con GPU NVIDIA el entrenamiento es unas 10 veces más rápido.

```bash
git clone <url-del-repositorio>
cd <repositorio>
python -m venv .venv && source .venv/bin/activate   # opcional, recomendado
python reproducir.py
```

`reproducir.py` instala las dependencias que falten y ejecuta todo el flujo:

1. descarga los metadatos del dataset desde figshare;
2. hace el análisis exploratorio y selecciona las 34.800 llamadas (semilla 42);
3. descarga solo esos audios, recorta la voz y los remuestrea a 128 kHz (~1,5 h la primera vez);
4. descarga los pesos de ImageNet;
5. entrena y evalúa el modelo principal (E3) y el baseline clásico (E0).

Los resultados quedan en `resultados/entrenamiento/<EXP>/`: `metricas.json`, curvas, matriz de confusión, Grad-CAM,
UMAP, una demo y el modelo (`mejor_modelo.pt`). Cada paso se salta si ya está hecho y todo se puede interrumpir y
relanzar: la descarga continúa donde se quedó y el entrenamiento retoma desde la última época.

| Comando | Qué hace |
|---|---|
| `python reproducir.py` | Datos + E3 (incluye E0) |
| `python reproducir.py --exp E1 E2` | Datos + las variantes indicadas (ver abajo) |
| `python reproducir.py --todos` | Datos + todas las variantes E1–E7 |
| `python reproducir.py --prueba` | Prueba rápida del flujo completo con 600 llamadas (unos minutos, sin GPU) |
| `python reproducir.py --solo-datos` | Solo prepara datos y pesos |

En este trabajo se han ejecutado **E0 y E3**. El código incluye además las variantes E1–E7, preparadas para un
estudio de ablación que queda como trabajo futuro (no hay resultados de ellas):

| EXP | Descripción |
|---|---|
| E0 | MFCC + Random Forest (baseline clásico; se calcula con E3) |
| E1 | ResNet-18 desde cero, sin aumentación |
| E2 | ResNet-18 preentrenada en ImageNet |
| **E3** | **EfficientNet-B0 preentrenada + aumentación + multitarea (modelo principal)** |
| E4a / E4b | E3 con espectrograma lineal / PCEN en lugar de Mel |
| E5 | E3 limitando el audio a ≤ 22 kHz (rango audible) |
| E6 | E3 sin la tarea de emisor |
| E7 | E3 con división por colonia completa (grupos nunca vistos) |

**Nota:** la división entrenamiento/validación/test se calcula con semilla fija, pero versiones distintas de pandas o
scikit-learn pueden producir otra partición. Las cifras de la tabla se obtuvieron en Kaggle; para reproducirlas
exactamente, ejecutar allí el notebook.

### Alternativa: Kaggle (GPU gratuita)

Los resultados de la tabla se obtuvieron con `notebooks/entrenamiento_kaggle.ipynb`, el mismo código que `src/entrenar.py`:

1. Preparar los datos con `python reproducir.py --solo-datos` y `python src/empaquetar_datos.py`.
2. Subir dos Datasets privados: **Murcielagos** (`data/murcielagos_datos.zip`) y **pesos-imagenet** (`pesos_imagenet/`).
3. `File → Import Notebook` → el `.ipynb`; `Add Input` → los dos datasets; `Accelerator → GPU T4 x2`.
4. Elegir `EXP` en la celda **Configuración** y `Save Version → Save & Run All (Commit)`.

### Determinismo

- Semilla 42 en la selección, el submuestreo y la división. La división train/val/test usa `StratifiedGroupKFold`
  (grupo = colonia + día + hora) y elige, entre 50 semillas, la más equilibrada por clase: 22.242 / 5.600 / 6.958 llamadas.
- `data/manifest_opcionB.csv` (versionado) lista exactamente las 34.800 llamadas usadas.
- El entrenamiento en GPU no es determinista bit a bit (cuDNN): puede haber variaciones pequeñas entre ejecuciones.

## Estructura del repositorio

```
reproducir.py                 punto de entrada: datos → pesos → entrenamiento → resultados
src/
  descargar_metadatos.py        metadatos e índice de ficheros de figshare
  eda.py                        análisis exploratorio, figuras y selección de las 34.800 llamadas
  descargar_audios.py           descarga selectiva de los zip remotos, recorte de voz y remuestreo 250 → 128 kHz
  descargar_pesos.py            pesos de ImageNet (EfficientNet-B0, ResNet-18)
  entrenar.py                   entrenamiento y evaluación de un experimento (generado desde el notebook)
  empaquetar_datos.py           zip de datos para Kaggle
  figuras_presentacion.py       figuras de la presentación
notebooks/
  entrenamiento_kaggle.ipynb    el mismo pipeline como notebook para Kaggle
  construir_notebook.py         fuente única: genera el notebook y src/entrenar.py
data/manifest_opcionB.csv     las 34.800 llamadas usadas (contexto, emisor, colonia, segmentos de voz)
docs/documentacion_tecnica.md datos, división, entrada, arquitectura, entrenamiento, evaluación y experimentos
figuras/eda/                  figuras del análisis exploratorio
resultados/                   resumen del EDA y resultados de cada experimento
presentacion/                 diapositivas (fuente) y figuras
```

## Referencias

- Prat, Y., Taub, M., Pratt, E. y Yovel, Y. (2017). An annotated dataset of Egyptian fruit bat vocalizations across
  varying contexts and during vocal ontogeny. *Scientific Data*, 4, 170143. Datos: figshare, DOI 10.6084/m9.figshare.c.3666502 (CC0).
- Prat, Y., Taub, M. y Yovel, Y. (2016). Everyday bat vocalizations contain information about emitter, addressee,
  context, and behavior. *Scientific Reports*, 6, 39419.
- Tan, M. y Le, Q. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *ICML*.
- Park, D. S. et al. (2019). SpecAugment: A simple data augmentation method for automatic speech recognition. *Interspeech*.
