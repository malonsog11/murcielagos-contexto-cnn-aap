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
  baseline clásico (MFCC + Random Forest) y el resultado publicado (MFCC + GMM, 61 % en 4 contextos).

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
- Acierto por clase en test: Isolation 0,96 · Separation 0,92 · Fighting 0,72 · Feeding 0,69 · Mating protest 0,58 ·
  Sleeping 0,58 · Threat-like 0,36 · Biting 0,30 · Kissing 0,16 · Grooming 0,03.
- Grad-CAM: las activaciones caen sobre las sílabas y sus armónicos, no sobre el relleno ni el fondo
  ([figura](resultados/entrenamiento/E3/grad_cam.png)).

Ficheros: [`resultados/entrenamiento/E3/`](resultados/entrenamiento/E3/) (métricas, historial, curvas, matriz de
confusión, Grad-CAM y modelo) y [`resultados/entrenamiento/E0/`](resultados/entrenamiento/E0/).

## Documentación técnica

### 1. Problema

Dada una vocalización de murciélago egipcio de la fruta (*Rousettus aegyptiacus*), predecir:

1. **Contexto social** en el que se emite (tarea principal, 10 clases).
2. **Individuo emisor** (tarea secundaria, 13 murciélagos con al menos 300 llamadas de emisor conocido).

Ambas tareas comparten una misma red (aprendizaje multitarea). La referencia publicada es Prat et al. (2016):
MFCC + GMM-UBM, con un 61 % de balanced accuracy en 4 contextos agresivos (azar: 25 %) y un 71 % en emisor con 7
hembras (azar: 14 %).

### 2. Datos

**Origen.** Prat, Taub, Pratt y Yovel (2017), *Scientific Data* 4:170143. Colonias en cautividad grabadas 24 h con
micrófonos ultrasónicos y vídeo infrarrojo (Universidad de Tel Aviv). 293.238 WAV a 250 kHz / 16 bit (~97 GB en 30 zip)
y 91.080 anotaciones hechas a partir del vídeo. Licencia CC0. Calidad medida por los autores sobre 435 grabaciones
re-anotadas: 96 % de acierto en contexto y 97,9 % en emisor.

**Selección de clases.** De los 13 contextos se descartan *Unknown* (sin significado), *General* (contexto no
especificado) y *Landing* (16 ejemplos). Quedan 10 clases; *Sleeping* se submuestrea de 33.997 a 8.000 (semilla 42):

| Contexto | Llamadas | Contexto | Llamadas |
|---|---|---|---|
| Sleeping | 8.000 | Biting | 1.788 |
| Fighting | 7.963 | Threat-like | 1.065 |
| Feeding | 6.683 | Separation | 504 |
| Isolation (crías) | 5.714 | Grooming | 383 |
| Mating protest | 2.338 | Kissing | 362 |

Total: **34.800 llamadas** (desbalance de 22:1 tras el submuestreo; 94:1 en el dataset original).

**Descarga selectiva** (`src/descargar_audios.py`). Figshare admite peticiones HTTP por rangos, así que con `remotezip`
se extrae cada WAV de su zip remoto sin bajar los 97 GB. En el mismo paso:
- se recorta del primer al último segmento con voz (de `FileInfo.csv`), con 50 ms de margen: la voz real dura una
  mediana de 0,22 s dentro de ficheros de 1,3–3,7 s;
- se remuestrea de 250 a 128 kHz (`resample_poly`): la energía de las llamadas sociales está por debajo de ~60 kHz.

Resultado: 7,8 GB, duración media 0,89 s. `data/manifest_opcionB.csv` guarda, para cada llamada, la ruta, el contexto,
el emisor, la colonia (tratamiento), la hora de grabación y los segmentos de voz.

**Análisis exploratorio** (`src/eda.py`, figuras en `figuras/eda/`):
- el emisor solo se conoce en el 43 % de las anotaciones (en el resto es ambiguo o desconocido);
- cada individuo y cada colonia tienen un perfil de contextos distinto: la red podría aprender “quién” o “dónde” en
  lugar de “de qué”, lo que motiva la división por grupos;
- los contextos tienen un patrón horario muy marcado (comida al anochecer, apareamiento al amanecer). La hora **no** se
  usa como entrada: el modelo solo ve el sonido.

### 3. División train / validación / test

Llamadas consecutivas de una misma ráfaga son casi idénticas; si caen a ambos lados de la división, la métrica se
infla. Se usa `StratifiedGroupKFold` (test = 1/5; validación = 1/5 del resto) con **grupo = colonia + día + hora**,
probando 50 semillas y eligiendo la que deja cada clase más cerca de su proporción esperada.

Se agrupa por hora y no por día porque 386 de las 504 llamadas de *Separation* pertenecen a un único episodio de un mismo
día: agrupando por día, el test se quedaba con solo 9 ejemplos de esa clase.

| Partición | Llamadas | Separation |
|---|---|---|
| Entrenamiento | 22.242 | 292 |
| Validación | 5.600 | 114 |
| Test | 6.958 | 98 |

### 4. Representación de entrada

- **Ventana de 1 s.** En entrenamiento se coloca al azar, centrada en una sílaba el 70 % de las veces; en evaluación, al
  inicio del recorte. Si el audio es más corto, se rellena con ceros.
- **Espectrograma en GPU por lotes** (torchaudio): STFT con n_fft = 2048 (16 ms, 62,5 Hz por bin) y hop = 256 (2 ms);
  128 bandas Mel entre 2 y 64 kHz; escala en dB con suelo de 80 dB bajo el máximo.
- **Normalización por ejemplo** (media 0, desviación 1), para no depender de la ganancia de cada micrófono.
- Tensor de entrada: **1 × 128 × 500**.

### 5. Modelo

**EfficientNet-B0** (timm) preentrenada en ImageNet, con `in_chans=1` (la primera convolución suma los pesos RGB):

| Bloque | Salida |
|---|---|
| Entrada | 1 × 128 × 500 |
| Stem: conv 3×3 /2, 32 canales, BN, SiLU | 32 × 64 × 250 |
| 16 bloques MBConv en 7 etapas ([1, 2, 2, 3, 3, 4, 1]) con Squeeze-and-Excitation y SiLU | 320 × 4 × 16 |
| Conv 1×1, BN, SiLU | 1.280 × 4 × 16 |
| Pooling global medio + dropout 0,3 | 1.280 |
| Cabeza de contexto (lineal) / cabeza de emisor (lineal) | 10 / 13 logits |

4,0 M de parámetros en el backbone. Cada bloque MBConv
expande canales con una conv 1×1, aplica una convolución depthwise, recalibra los canales con Squeeze-and-Excitation y
proyecta con una conv 1×1 lineal, con atajo residual cuando coinciden dimensiones.

### 6. Entrenamiento

| Elemento | Valor |
|---|---|
| Pérdida | CE(contexto, pesos de clase ∝ 1/√frec.) + 0,5 · CE(emisor, `ignore_index` si el emisor no se conoce); label smoothing 0,1 |
| Muestreo | `WeightedRandomSampler` ∝ 1/√frecuencia de la clase |
| Optimizador | AdamW, weight decay 0,01 |
| Tasa de aprendizaje | 1e-3 en las cabezas, 3e-4 en el backbone; warmup de 1 época y decaimiento coseno |
| Fine-tuning | 2 épocas con el backbone congelado; después, toda la red |
| Batch / épocas | 64 / hasta 30, con early stopping (paciencia 6) sobre el F1 macro de validación |
| Precisión | mixta (AMP) |
| Aumentación | ganancia ±6 dB, ruido blanco (SNR 20–40 dB), SpecAugment (2 máscaras de frecuencia ≤ 12 bandas y 2 de tiempo ≤ 40 frames), posición aleatoria de la ventana. Sin volteos ni desplazamientos de tono |

Al final de cada época se guarda el estado completo (`estado.pt`), de modo que una ejecución interrumpida continúa
desde la época siguiente.

### 7. Evaluación e interpretabilidad

- **Métricas** (en test, una sola vez): F1 macro (principal), balanced accuracy, accuracy, balanced accuracy en los 4
  contextos agresivos (comparación con Prat et al. 2016) y, para el emisor, balanced accuracy y top-3.
- **Matriz de confusión** normalizada.
- **Grad-CAM** sobre el último mapa de activaciones: qué zonas de tiempo y frecuencia usa la red.
- **Demo:** una llamada de test al azar, reproducida 10 veces más lenta, con sus 3 predicciones más probables.

### 8. Limitaciones

- Una sola especie, en cautividad: los resultados no se trasladan directamente a murciélagos salvajes ni a otras especies.
- El modelo aprende correlaciones entre sonido y situación, no significado.
- Posibles atajos (individuo, colonia, sesión de grabación): la división por grupos evita mezclar ráfagas, pero el test
  comparte colonias con el entrenamiento. *Separation* (0,92) concentra 386 de sus 504 llamadas en un solo episodio.
- Etiquetas con un ~4 % de error estimado en contexto.

## Reproducir

Requisitos: Python 3.12 (probado; 3.11 o superior) y ~10 GB de disco. Con GPU NVIDIA el entrenamiento es unas 10 veces más rápido.

```bash
git clone https://github.com/malonsog11/murcielagos-contexto-cnn-aap.git
cd murcielagos-contexto-cnn-aap
python -m venv .venv && source .venv/bin/activate   # opcional, recomendado
python reproducir.py
```

`reproducir.py` instala las dependencias que falten y ejecuta todo el flujo:

1. descarga los metadatos del dataset desde figshare;
2. hace el análisis exploratorio y selecciona las 34.800 llamadas (semilla 42);
3. descarga solo esos audios, recorta la voz y los remuestrea a 128 kHz (~1,5 h la primera vez);
4. descarga los pesos de ImageNet;
5. entrena y evalúa el modelo principal (E3) y el baseline clásico (E0).

Los resultados quedan en `resultados/entrenamiento/E3/` y `E0/`: `metricas.json`, curvas, matriz de confusión,
Grad-CAM, una demo y el modelo (`mejor_modelo.pt`). Cada paso se salta si ya está hecho y todo se puede interrumpir y
relanzar: la descarga continúa donde se quedó y el entrenamiento retoma desde la última época.

| Comando | Qué hace |
|---|---|
| `python reproducir.py` | Datos + entrenamiento y evaluación de E3 y E0 |
| `python reproducir.py --prueba` | Prueba rápida del flujo completo con 600 llamadas (unos minutos, sin GPU) |
| `python reproducir.py --solo-datos` | Solo prepara datos y pesos |

| EXP | Descripción |
|---|---|
| E0 | MFCC + Random Forest (baseline clásico) |
| **E3** | **EfficientNet-B0 preentrenada + aumentación + multitarea (modelo principal)** |

**Nota:** la división entrenamiento/validación/test se calcula con semilla fija, pero versiones distintas de pandas o
scikit-learn pueden producir otra partición. Las cifras de la tabla se obtuvieron en Kaggle; para reproducirlas
exactamente, ejecutar allí el notebook.

### Alternativa: Kaggle (GPU gratuita)

Los resultados de la tabla se obtuvieron con `notebooks/entrenamiento_kaggle.ipynb`, el mismo código que `src/entrenar.py`:

1. Preparar los datos con `python reproducir.py --solo-datos` y `python src/empaquetar_datos.py`.
2. Subir dos Datasets privados: **Murcielagos** (`data/murcielagos_datos.zip`) y **pesos-imagenet** (`pesos_imagenet/`).
3. `File → Import Notebook` → el `.ipynb`; `Add Input` → los dos datasets; `Accelerator → GPU T4 x2`.
4. `Save Version → Save & Run All (Commit)`.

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
  descargar_pesos.py            pesos de ImageNet (EfficientNet-B0)
  entrenar.py                   entrenamiento y evaluación de E3 y E0 (generado desde el notebook)
  empaquetar_datos.py           zip de datos para Kaggle
notebooks/
  entrenamiento_kaggle.ipynb    el mismo pipeline como notebook para Kaggle
  construir_notebook.py         fuente única: genera el notebook y src/entrenar.py
data/manifest_opcionB.csv     las 34.800 llamadas usadas (contexto, emisor, colonia, segmentos de voz)
figuras/eda/                  figuras del análisis exploratorio
resultados/                   resumen del EDA y resultados de E3 y E0
```

## Referencias

- Prat, Y., Taub, M., Pratt, E. y Yovel, Y. (2017). An annotated dataset of Egyptian fruit bat vocalizations across
  varying contexts and during vocal ontogeny. *Scientific Data*, 4, 170143. Datos: figshare, DOI 10.6084/m9.figshare.c.3666502 (CC0).
- Prat, Y., Taub, M. y Yovel, Y. (2016). Everyday bat vocalizations contain information about emitter, addressee,
  context, and behavior. *Scientific Reports*, 6, 39419.
- Tan, M. y Le, Q. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *ICML*.
- Hu, J., Shen, L. y Sun, G. (2018). Squeeze-and-excitation networks. *CVPR*.
- Park, D. S. et al. (2019). SpecAugment: A simple data augmentation method for automatic speech recognition. *Interspeech*.
- Selvaraju, R. R. et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*.
