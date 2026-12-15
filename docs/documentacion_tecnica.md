# Documentación técnica

Descripción del pipeline tal y como está implementado. Para instalar y ejecutar, ver el [README](../README.md).

## 1. Problema

Dada una vocalización de murciélago egipcio de la fruta (*Rousettus aegyptiacus*), predecir:

1. **Contexto social** en el que se emite (tarea principal, 10 clases).
2. **Individuo emisor** (tarea secundaria, 13 murciélagos con al menos 300 llamadas de emisor conocido).

Ambas tareas comparten una misma red (aprendizaje multitarea). La referencia publicada es Prat et al. (2016):
MFCC + GMM-UBM, con un 61 % de balanced accuracy en 4 contextos agresivos (azar: 25 %) y un 71 % en emisor con 7
hembras (azar: 14 %).

## 2. Datos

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
- cada individuo y cada colonia tienen un perfil de contextos distinto: la red podría aprender «quién» o «dónde» en
  lugar de «de qué», lo que motiva la división por grupos;
- los contextos tienen un patrón horario muy marcado (comida al anochecer, apareamiento al amanecer). La hora **no** se
  usa como entrada: el modelo solo ve el sonido.

## 3. División train / validación / test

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

E7 usa una división más estricta, por colonia completa, para medir la generalización a grupos nunca vistos.

## 4. Representación de entrada

- **Ventana de 1 s.** En entrenamiento se coloca al azar, centrada en una sílaba el 70 % de las veces; en evaluación, al
  inicio del recorte. Si el audio es más corto, se rellena con ceros.
- **Espectrograma en GPU por lotes** (torchaudio): STFT con n_fft = 2048 (16 ms, 62,5 Hz por bin) y hop = 256 (2 ms);
  128 bandas Mel entre 2 y 64 kHz; escala en dB con suelo de 80 dB bajo el máximo.
- **Normalización por ejemplo** (media 0, desviación 1), para no depender de la ganancia de cada micrófono.
- Tensor de entrada: **1 × 128 × 500**. Las variantes lineal y PCEN (E4) se eligen con un parámetro, sin reprocesar datos.

## 5. Modelo

**EfficientNet-B0** (timm) preentrenada en ImageNet, con `in_chans=1` (la primera convolución suma los pesos RGB):

| Bloque | Salida |
|---|---|
| Entrada | 1 × 128 × 500 |
| Stem: conv 3×3 /2, 32 canales, BN, SiLU | 32 × 64 × 250 |
| 16 bloques MBConv en 7 etapas ([1, 2, 2, 3, 3, 4, 1]) con Squeeze-and-Excitation y SiLU | 320 × 4 × 16 |
| Conv 1×1, BN, SiLU | 1.280 × 4 × 16 |
| Pooling global medio + dropout 0,3 | 1.280 |
| Cabeza de contexto (lineal) / cabeza de emisor (lineal) | 10 / 13 logits |

4,0 M de parámetros en el backbone (ResNet-18, usada como referencia en E1 y E2, tiene 11,2 M). Cada bloque MBConv
expande canales con una conv 1×1, aplica una convolución depthwise, recalibra los canales con Squeeze-and-Excitation y
proyecta con una conv 1×1 lineal, con atajo residual cuando coinciden dimensiones.

## 6. Entrenamiento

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

## 7. Evaluación e interpretabilidad

- **Métricas** (en test, una sola vez): F1 macro (principal), balanced accuracy, accuracy, balanced accuracy en los 4
  contextos agresivos (comparación con Prat et al. 2016) y, para el emisor, balanced accuracy y top-3.
- **Matriz de confusión** normalizada.
- **Grad-CAM** sobre el último mapa de activaciones: qué zonas de tiempo y frecuencia usa la red.
- **UMAP** de los embeddings de test, coloreados por contexto y por emisor.
- **Demo:** una llamada de test al azar, reproducida 10 veces más lenta, con sus 3 predicciones más probables.

## 8. Experimentos

Se han ejecutado E0 (baseline clásico) y E3 (modelo principal). E1–E7 están implementados como variantes de
configuración para un estudio de ablación futuro y no tienen resultados.

| EXP | Cambio respecto a E3 | Pregunta |
|---|---|---|
| E0 | MFCC (media, desviación y deltas) + Random Forest | ¿Qué consigue un método clásico con el mismo split? |
| E1 | ResNet-18 desde cero, sin aumentación ni multitarea | Baseline profundo |
| E2 | ResNet-18 preentrenada, sin aumentación ni multitarea | ¿Ayuda el preentrenamiento? |
| **E3** | — | **Modelo principal** |
| E4a / E4b | Espectrograma lineal / PCEN | ¿Es adecuada la escala Mel, pensada para el oído humano? |
| E5 | Banda limitada a ≤ 22 kHz | ¿Importa el contenido ultrasónico? |
| E6 | Sin la cabeza de emisor | ¿Ayuda la multitarea al contexto? |
| E7 | División por colonia completa | ¿Generaliza a grupos nunca vistos? |

## 9. Limitaciones

- Una sola especie, en cautividad: los resultados no se trasladan directamente a murciélagos salvajes ni a otras especies.
- El modelo aprende correlaciones entre sonido y situación, no significado.
- Posibles atajos (individuo, colonia, sesión de grabación): se inspeccionan con Grad-CAM; medirlos con una división
  por colonia completa (E7) queda como trabajo futuro.
- Etiquetas con un ~4 % de error estimado en contexto.

## 10. Referencias

- Prat, Y., Taub, M., Pratt, E. y Yovel, Y. (2017). An annotated dataset of Egyptian fruit bat vocalizations across varying contexts and during vocal ontogeny. *Scientific Data*, 4, 170143.
- Prat, Y., Taub, M. y Yovel, Y. (2016). Everyday bat vocalizations contain information about emitter, addressee, context, and behavior. *Scientific Reports*, 6, 39419.
- Tan, M. y Le, Q. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *ICML*.
- He, K. et al. (2016). Deep residual learning for image recognition. *CVPR*.
- Hu, J., Shen, L. y Sun, G. (2018). Squeeze-and-excitation networks. *CVPR*.
- Park, D. S. et al. (2019). SpecAugment: A simple data augmentation method for automatic speech recognition. *Interspeech*.
- Selvaraju, R. R. et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*.
- Lostanlen, V. et al. (2019). Per-channel energy normalization: Why and how. *IEEE Signal Processing Letters*.
- McInnes, L., Healy, J. y Melville, J. (2018). UMAP: Uniform manifold approximation and projection for dimension reduction. *arXiv:1802.03426*.
