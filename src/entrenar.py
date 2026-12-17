"""Entrenamiento y evaluación de E3 (CNN) y del baseline E0 (MFCC + Random Forest) en local.

Mismo código que notebooks/entrenamiento_kaggle.ipynb, sección a sección. Se ejecuta a través de
reproducir.py, que fija MURCIELAGOS_REPO (raíz del repositorio con data/ y pesos_imagenet/).
"""
import matplotlib
matplotlib.use("Agg")

import os, json, time, math, random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchaudio
import timm
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import (balanced_accuracy_score, f1_score, confusion_matrix,
                             classification_report, accuracy_score)

DIR_KAGGLE = Path("/kaggle")
EN_KAGGLE = (DIR_KAGGLE / "input").exists()
RAIZ_REPO = os.environ.get("MURCIELAGOS_REPO")   # lo fija reproducir.py al ejecutar en local
PRUEBA = bool(os.environ.get("MURCIELAGOS_PRUEBA"))
if not EN_KAGGLE and not RAIZ_REPO:
    raise SystemExit("Este notebook se ejecuta en Kaggle. Para ejecutar en local: python reproducir.py")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEVICE, "| torch", torch.__version__, "| timm", timm.__version__)
if DEVICE == "cuda":
    print(torch.cuda.get_device_name(0))
else:
    print("AVISO: sin GPU. En Kaggle: Settings → Accelerator → GPU T4 x2. En CPU, E3 tarda unas 10 h.")

if EN_KAGGLE:
    encontrados = sorted((DIR_KAGGLE / "input").rglob("manifest_opcionB.csv"))
    if not encontrados:
        raise FileNotFoundError("No encuentro los datos: en el panel derecho, Add Input → Your Datasets → Murcielagos.")
    RAIZ_DATOS = encontrados[0].parent.parent
    DIR_RESULTADOS_BASE = DIR_KAGGLE / "working" / "resultados"
else:
    RAIZ_DATOS = Path(RAIZ_REPO)
    DIR_RESULTADOS_BASE = RAIZ_DATOS / "resultados" / "entrenamiento"
print("Datos en", RAIZ_DATOS)

manifest = pd.read_csv(RAIZ_DATOS / "data" / "manifest_opcionB.csv")
manifest = manifest[manifest["ruta"].map(lambda r: (RAIZ_DATOS / r).exists())].reset_index(drop=True)
manifest["segmentos_voz_s"] = manifest["segmentos_voz_s"].map(json.loads)
if PRUEBA:  # prueba rápida: como mucho 150 llamadas por contexto
    manifest = manifest.groupby("NombreContexto").sample(frac=1, random_state=0).groupby("NombreContexto").head(150)
    manifest = manifest.reset_index(drop=True)
print(len(manifest), "audios")
manifest.groupby("NombreContexto").size().sort_values()

CLASES = ["Separation", "Biting", "Feeding", "Fighting", "Grooming",
          "Isolation", "Kissing", "Mating protest", "Threat-like", "Sleeping"]
AGRESIVOS = ["Feeding", "Fighting", "Mating protest", "Sleeping"]  # comparables con Prat et al. 2016

BASE = dict(
    arquitectura="efficientnet_b0", preentrenado=True,
    espectrograma="mel",
    fmax=64_000,                    # Hz
    ventana_s=1.0,                  # duración de la entrada
    augment=True, mixup=0.0,
    multitarea=True, lambda_emisor=0.5, min_llamadas_emisor=300,
    split="hora",                   # grupo = tratamiento + día + hora
    epocas=30, epocas_congelado=2, batch=64, lr=1e-3, lr_backbone=3e-4,
    weight_decay=1e-2, label_smoothing=0.1, paciencia=6,
    num_workers=2, semilla=42, max_lotes_epoca=None,
)
EXP = "E3"
CFG = dict(BASE)
if PRUEBA:  # prueba rápida: 1 época de 3 lotes
    CFG.update(epocas=1, epocas_congelado=1, batch=8, max_lotes_epoca=3, num_workers=0, min_llamadas_emisor=1)
DIR_RES = DIR_RESULTADOS_BASE / EXP
DIR_RES.mkdir(parents=True, exist_ok=True)
SR = 128_000

def fijar_semilla(s):
    '''Fija la semilla de random, NumPy y PyTorch (CPU y GPU) para que la ejecución sea reproducible.'''
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
fijar_semilla(CFG["semilla"])
print(EXP, json.dumps(CFG, indent=1))

df = manifest.copy()
_t = pd.to_datetime(df["RecTime"])
df["grupo"] = df["Treatment"].astype(str) + "_" + _t.dt.strftime("%Y-%m-%d_%H")
df["y"] = df["NombreContexto"].map({c: i for i, c in enumerate(CLASES)})

def separar(d, semilla, intentos=50):
    '''Divide d en dos partes (80/20) sin romper grupos y estratificando por clase. Prueba `intentos` semillas y devuelve (resto, parte) con el reparto más equilibrado.'''
    # Algunas clases (p. ej. Separation) se concentran en pocos días: con una sola semilla el reparto
    # por grupos puede dejar casi todos sus ejemplos en una partición. Se prueban varias semillas y
    # se elige la que deja cada clase más cerca del 20 % esperado (peor clase), sin romper los grupos.
    mejor, mejor_err = None, 9.9
    for k in range(intentos):
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=semilla * 1000 + k)
        a, b = next(sgkf.split(d, d["y"], d["grupo"]))
        frac = d.iloc[b]["y"].value_counts() / d["y"].value_counts()
        err = (frac.reindex(d["y"].unique()).fillna(0) - 0.2).abs().max()
        if err < mejor_err:
            mejor, mejor_err = (a, b), err
    a, b = mejor
    print(f"  peor desviación por clase respecto al 20 %: {mejor_err:.3f}")
    return d.iloc[a].copy(), d.iloc[b].copy()

resto, test = separar(df, CFG["semilla"])
train, val = separar(resto, CFG["semilla"] + 1)
assert not set(train.grupo) & set(test.grupo) and not set(val.grupo) & set(test.grupo)

# Emisores: individuos con >= N llamadas (emisor conocido, ID > 0). El resto -> -100 (se ignora en la pérdida)
cuenta = df.loc[df.Emitter > 0, "Emitter"].value_counts()
EMISORES = sorted(cuenta[cuenta >= CFG["min_llamadas_emisor"]].index.tolist())
mapa_em = {e: i for i, e in enumerate(EMISORES)}
for d in (train, val, test):
    d["y_em"] = d["Emitter"].map(mapa_em).fillna(-100).astype(int)

resumen = pd.DataFrame({n: d["NombreContexto"].value_counts() for n, d in
                        [("train", train), ("val", val), ("test", test)]}).reindex(CLASES).fillna(0).astype(int)
print(f"{len(EMISORES)} emisores para la tarea secundaria")
resumen

N_MUESTRAS = int(CFG["ventana_s"] * SR)

class Vocalizaciones(torch.utils.data.Dataset):
    '''Dataset de PyTorch: devuelve (audio de 1 s a 128 kHz, contexto, emisor). En entrenamiento la ventana se coloca al azar, centrada en una sílaba el 70 % de las veces; en evaluación, al inicio del recorte. Los audios cortos se rellenan con ceros.'''
    def __init__(self, d, entrenar):
        self.d = d.reset_index(drop=True); self.entrenar = entrenar
    def __len__(self):
        return len(self.d)
    def __getitem__(self, i):
        f = self.d.iloc[i]
        x, sr = sf.read(RAIZ_DATOS / f.ruta, dtype="float32")
        if len(x) > N_MUESTRAS:
            if self.entrenar:
                if random.random() < 0.7 and f.segmentos_voz_s:   # centrar cerca de una sílaba
                    s, _ = random.choice(f.segmentos_voz_s)
                    ini = int(s * SR) - random.randint(0, N_MUESTRAS // 4)
                else:
                    ini = random.randint(0, len(x) - N_MUESTRAS)
                ini = min(max(ini, 0), len(x) - N_MUESTRAS)
            else:
                ini = 0
            x = x[ini:ini + N_MUESTRAS]
        else:
            pad = N_MUESTRAS - len(x)
            izq = random.randint(0, pad) if self.entrenar else 0
            x = np.pad(x, (izq, pad - izq))
        return torch.from_numpy(x), int(f.y), int(f.y_em)

def cargador(d, entrenar):
    '''DataLoader de una partición. En entrenamiento usa un WeightedRandomSampler con peso ∝ 1/√frecuencia de la clase.'''
    sampler = None
    if entrenar:  # muestreo balanceado suave: peso ~ 1/sqrt(frecuencia de la clase)
        w = 1 / np.sqrt(d["y"].map(d["y"].value_counts()).values)
        sampler = torch.utils.data.WeightedRandomSampler(w, num_samples=len(d), replacement=True)
    return torch.utils.data.DataLoader(Vocalizaciones(d, entrenar), batch_size=CFG["batch"],
                                       sampler=sampler, shuffle=False, num_workers=CFG["num_workers"],
                                       pin_memory=DEVICE == "cuda", drop_last=entrenar)

dl_train, dl_val, dl_test = cargador(train, True), cargador(val, False), cargador(test, False)

class Espectrograma(nn.Module):
    '''Audio (B, T) → espectrograma log-Mel normalizado (B, 1, 128, 500), calculado en GPU: STFT, 128 bandas Mel de 2 a 64 kHz, dB con suelo de 80 dB y normalización por ejemplo (media 0, desviación 1).'''
    # STFT a 128 kHz: n_fft=2048 (16 ms, 62,5 Hz/bin), hop=256 (2 ms) -> ~500 frames por segundo.
    # f_min = 2 kHz: por debajo solo hay líneas de ruido del montaje y, con 128 bandas Mel,
    # una resolución menor dejaría bandas vacías.
    def __init__(self, tipo, fmax, n_bins=128, n_fft=2048, fmin=2000, top_db=80.0):
        super().__init__()
        self.tipo, self.n_bins, self.top_db = tipo, n_bins, top_db
        self.stft = torchaudio.transforms.Spectrogram(n_fft=n_fft, hop_length=256, power=2.0)
        self.mel = torchaudio.transforms.MelScale(n_mels=n_bins, sample_rate=SR, f_min=fmin,
                                                  f_max=fmax, n_stft=n_fft // 2 + 1)
    def forward(self, x):                                  # x: (B, T)
        S = self.stft(x)                                   # (B, 513, frames)
        S = 10 * torch.log10(self.mel(S) + 1e-10)
        # suelo de 80 dB bajo el máximo: el relleno de ceros no domina la normalización
        S = torch.maximum(S, S.amax((1, 2), keepdim=True) - self.top_db)
        S = S.unsqueeze(1)                                 # (B, 1, F, T)
        m, sd = S.mean((2, 3), keepdim=True), S.std((2, 3), keepdim=True)
        return (S - m) / (sd + 1e-5)

class SpecAugment(nn.Module):
    '''Aumentación sobre el espectrograma: 2 máscaras de frecuencia (≤ 12 bandas) y 2 de tiempo (≤ 40 frames), distintas para cada ejemplo.'''
    def __init__(self):
        super().__init__()
        self.f = torchaudio.transforms.FrequencyMasking(12, iid_masks=True)
        self.t = torchaudio.transforms.TimeMasking(40, iid_masks=True)
    def forward(self, S):
        for _ in range(2):
            S = self.t(self.f(S))
        return S

def augment_onda(x):
    '''Aumentación sobre la forma de onda: ganancia aleatoria de ±6 dB y ruido blanco con SNR de 20–40 dB.'''
    # ganancia aleatoria +-6 dB y ruido blanco de baja amplitud (SNR 20-40 dB)
    g = 10 ** (torch.empty(x.shape[0], 1, device=x.device).uniform_(-6, 6) / 20)
    x = x * g
    snr = torch.empty(x.shape[0], 1, device=x.device).uniform_(20, 40)
    p = x.pow(2).mean(1, keepdim=True).clamp_min(1e-10)
    return x + torch.randn_like(x) * torch.sqrt(p / 10 ** (snr / 10))

espectro = Espectrograma(CFG["espectrograma"], CFG["fmax"]).to(DEVICE)
specaug = SpecAugment().to(DEVICE)

# Visualización: un ejemplo por contexto (figura para la memoria)
fig, axs = plt.subplots(2, 5, figsize=(18, 6))
for ax, c in zip(axs.flat, CLASES):
    if not (train.NombreContexto == c).any():
        ax.axis("off"); continue
    fila = train[train.NombreContexto == c].iloc[0]
    x = torch.from_numpy(sf.read(RAIZ_DATOS / fila.ruta, dtype="float32")[0][:N_MUESTRAS])
    x = F.pad(x, (0, N_MUESTRAS - len(x)))
    S = espectro(x[None].to(DEVICE))[0, 0].cpu()
    ax.imshow(S, origin="lower", aspect="auto", cmap="magma",
              extent=[0, CFG["ventana_s"], 0, S.shape[0]])
    ax.set_title(c); ax.set_xlabel("s"); ax.set_ylabel(f"banda {CFG['espectrograma']} (2–{CFG['fmax'] // 1000} kHz)")
plt.tight_layout(); plt.savefig(DIR_RES / "espectrogramas_por_contexto.png", dpi=130); plt.close('all')

class RedMurcielagos(nn.Module):
    '''EfficientNet-B0 (timm, 1 canal de entrada) con pooling global, dropout 0,3 y dos cabezas lineales: contexto y emisor. forward(S) devuelve (logits de contexto, logits de emisor o None, embedding de 1.280); con guardar_mapa=True conserva el último mapa de activaciones para Grad-CAM.'''
    def __init__(self, arq, preentrenado, n_ctx, n_em):
        super().__init__()
        extra = {}
        if preentrenado:  # pesos de ImageNet locales (Kaggle se ejecuta sin Internet)
            donde = DIR_KAGGLE / "input" if EN_KAGGLE else Path(RAIZ_REPO) / "pesos_imagenet"
            locales = sorted(donde.rglob(f"{arq}.safetensors"))
            if locales:
                extra = dict(pretrained_cfg_overlay=dict(file=str(locales[0])))
                print("Pesos de ImageNet desde", locales[0])
            else:
                print(f"AVISO: no encuentro {arq}.safetensors; timm intentará descargarlo")
        self.backbone = timm.create_model(arq, pretrained=preentrenado, in_chans=1, num_classes=0,
                                          global_pool="", **extra)
        c = self.backbone.num_features
        self.drop = nn.Dropout(0.3)
        self.cabeza_ctx = nn.Linear(c, n_ctx)
        self.cabeza_em = nn.Linear(c, n_em) if n_em else None
        self.mapa = None
    def forward(self, S, guardar_mapa=False):
        A = self.backbone(S)                     # (B, C, h, w)
        if guardar_mapa:
            A.retain_grad(); self.mapa = A
        emb = A.mean((2, 3))
        z = self.drop(emb)
        return self.cabeza_ctx(z), (self.cabeza_em(z) if self.cabeza_em is not None else None), emb

n_em = len(EMISORES) if CFG["multitarea"] else 0
modelo = RedMurcielagos(CFG["arquitectura"], CFG["preentrenado"], len(CLASES), n_em).to(DEVICE)
print(f"{sum(p.numel() for p in modelo.parameters()) / 1e6:.1f} M parámetros")

frec = train["y"].value_counts().reindex(range(len(CLASES))).fillna(0).values
if (frec == 0).any():
    print("AVISO: clases sin ejemplos en train:", [CLASES[i] for i in np.where(frec == 0)[0]])
frec = np.maximum(frec, 1)
pesos = torch.tensor((1 / np.sqrt(frec)) / (1 / np.sqrt(frec)).mean(), dtype=torch.float32, device=DEVICE)
crit_ctx = nn.CrossEntropyLoss(weight=pesos, label_smoothing=CFG["label_smoothing"])
crit_em = nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=CFG["label_smoothing"])

def preparar(x, entrenar):
    '''Lleva un lote de audio a la GPU y lo convierte en espectrograma; en entrenamiento aplica las aumentaciones (onda y SpecAugment).'''
    x = x.to(DEVICE, non_blocking=True)
    if entrenar and CFG["augment"]:
        x = augment_onda(x)
    with torch.no_grad():
        S = espectro(x)
    if entrenar and CFG["augment"]:
        S = specaug(S)
    return S

def perdida(lc, le, y, yem):
    '''Pérdida multitarea: CE(contexto) + λ · CE(emisor). Los emisores desconocidos (-100) se ignoran.'''
    l = crit_ctx(lc, y)
    if le is not None and (yem != -100).any():
        l = l + CFG["lambda_emisor"] * crit_em(le, yem)
    return l

@torch.no_grad()
def evaluar(dl):
    '''Predice todo un DataLoader. Devuelve un dict con probabilidades (p), etiquetas (y), predicciones (pred), embeddings (emb), F1 macro (f1), balanced accuracy (ba) y, si hay cabeza de emisor, pe e ye.'''
    modelo.eval(); P, Y, PE, YE, EMB = [], [], [], [], []
    for x, y, yem in dl:
        with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
            lc, le, emb = modelo(preparar(x, False))
        P.append(lc.float().softmax(1).cpu()); Y.append(y); EMB.append(emb.float().cpu())
        if le is not None:
            PE.append(le.float().softmax(1).cpu()); YE.append(yem)
    out = dict(p=torch.cat(P).numpy(), y=torch.cat(Y).numpy(), emb=torch.cat(EMB).numpy())
    if PE:
        out.update(pe=torch.cat(PE).numpy(), ye=torch.cat(YE).numpy())
    out["pred"] = out["p"].argmax(1)
    out["f1"] = f1_score(out["y"], out["pred"], average="macro")
    out["ba"] = balanced_accuracy_score(out["y"], out["pred"])
    return out

def optimizador(fase):
    '''AdamW para la fase indicada: en la fase 1 el backbone está congelado y solo se entrenan las cabezas (lr 1e-3); en la fase 2 se entrena todo, con lr 3e-4 en el backbone. Weight decay 0,01.'''
    bb = list(modelo.backbone.parameters())
    cabezas = [p for n, p in modelo.named_parameters() if not n.startswith("backbone")]
    for p in bb:
        p.requires_grad = fase == 2
    grupos = [dict(params=cabezas, lr=CFG["lr"])]
    if fase == 2:
        grupos.append(dict(params=bb, lr=CFG["lr_backbone"]))
    return torch.optim.AdamW(grupos, weight_decay=CFG["weight_decay"])

def programacion(opt, ep_inicio_fase, lotes):
    '''Planificador de la tasa de aprendizaje: warmup lineal de 1 época y decaimiento coseno hasta el final del entrenamiento.'''
    restantes = (CFG["epocas"] - ep_inicio_fase + 1) * lotes
    warm = max(1, lotes)
    return torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) *
                                             0.5 * (1 + math.cos(math.pi * min(s, restantes) / restantes)))

def entrenar():
    '''Bucle de entrenamiento con fine-tuning en dos fases, early stopping sobre el F1 macro de validación y guardado del mejor modelo. Reanudable: guarda el estado completo en estado.pt al final de cada época. Devuelve el historial.'''
    # Al final de cada época guarda el estado completo (estado.pt en /kaggle/working): si la sesión se corta,
    # al volver a ejecutar continúa desde la época siguiente. Si ya terminó, no reentrena.
    ruta_estado = DIR_RES / "estado.pt"
    lotes = min(len(dl_train), CFG["max_lotes_epoca"] or 10**9)
    scaler = torch.amp.GradScaler(enabled=DEVICE == "cuda")
    historial, mejor, sin_mejora, ep_ini, opt, fase = [], -1, 0, 1, None, None
    if ruta_estado.exists():
        e = torch.load(ruta_estado, map_location=DEVICE, weights_only=False)
        if e.get("cfg") != CFG:
            print("AVISO: estado.pt es de otra configuración; se ignora y se entrena desde cero")
        else:
            historial, mejor, sin_mejora = e["historial"], e["mejor"], e["sin_mejora"]
            if e["terminado"]:
                print(f"{EXP} ya estaba entrenado ({len(historial)} épocas): se pasa a la evaluación")
                return pd.DataFrame(historial)
            modelo.load_state_dict(e["modelo"])
            fase, ep_ini = e["fase"], e["epoca"] + 1
            opt = optimizador(fase); opt.load_state_dict(e["opt"])
            sched = programacion(opt, e["ep_inicio_fase"], lotes); sched.load_state_dict(e["sched"])
            scaler.load_state_dict(e["scaler"])
            random.setstate(e["rng_py"]); np.random.set_state(e["rng_np"]); torch.set_rng_state(e["rng_torch"].cpu())
            ep_inicio_fase = e["ep_inicio_fase"]
            print(f"Reanudando {EXP} desde la época {ep_ini} (mejor F1 de validación hasta ahora: {mejor:.3f})")
    terminado = False
    for ep in range(ep_ini, CFG["epocas"] + 1):
        nueva_fase = 1 if ep <= CFG["epocas_congelado"] and CFG["preentrenado"] else 2
        if opt is None or nueva_fase != fase:
            fase, ep_inicio_fase = nueva_fase, ep
            opt = optimizador(fase); sched = programacion(opt, ep, lotes)
        modelo.train(); t0, suma = time.time(), 0.0
        for i, (x, y, yem) in enumerate(dl_train):
            if i >= lotes:
                break
            S, y, yem = preparar(x, True), y.to(DEVICE), yem.to(DEVICE)
            if CFG["mixup"] > 0:
                lam = np.random.beta(CFG["mixup"], CFG["mixup"]); idx = torch.randperm(S.shape[0], device=DEVICE)
                S = lam * S + (1 - lam) * S[idx]
            with torch.autocast(DEVICE, enabled=DEVICE == "cuda"):
                lc, le, _ = modelo(S)
                if CFG["mixup"] > 0:
                    l = lam * perdida(lc, le, y, yem) + (1 - lam) * perdida(lc, le, y[idx], yem[idx])
                else:
                    l = perdida(lc, le, y, yem)
            opt.zero_grad(set_to_none=True)
            scaler.scale(l).backward(); scaler.step(opt); scaler.update(); sched.step()
            suma += l.item()
        ev = evaluar(dl_val)
        historial.append(dict(epoca=ep, fase=fase, loss=suma / lotes, val_f1=ev["f1"], val_ba=ev["ba"]))
        print(f"ep {ep:2d} fase {fase} | loss {suma / lotes:.3f} | val F1 {ev['f1']:.3f} BA {ev['ba']:.3f} | {time.time() - t0:.0f}s")
        if ev["f1"] > mejor:
            mejor, sin_mejora = ev["f1"], 0
            torch.save(modelo.state_dict(), DIR_RES / "mejor_modelo.pt")
        else:
            sin_mejora += 1
            if sin_mejora >= CFG["paciencia"] and fase == 2:
                print("Early stopping"); terminado = True
        terminado = terminado or ep == CFG["epocas"]
        tmp = DIR_RES / "estado.pt.tmp"
        torch.save(dict(cfg=CFG, epoca=ep, fase=fase, ep_inicio_fase=ep_inicio_fase, historial=historial,
                        mejor=mejor, sin_mejora=sin_mejora, terminado=terminado,
                        modelo=modelo.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        scaler=scaler.state_dict(), rng_py=random.getstate(), rng_np=np.random.get_state(),
                        rng_torch=torch.get_rng_state()), tmp)
        tmp.replace(ruta_estado)
        if terminado:
            break
    return pd.DataFrame(historial)

hist = entrenar()
hist.to_csv(DIR_RES / "historial.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].plot(hist.epoca, hist.loss); ax[0].set_title("Pérdida de entrenamiento"); ax[0].set_xlabel("época")
ax[1].plot(hist.epoca, hist.val_f1, label="F1 macro"); ax[1].plot(hist.epoca, hist.val_ba, label="Balanced acc.")
ax[1].set_title("Validación"); ax[1].set_xlabel("época"); ax[1].legend()
plt.tight_layout(); plt.savefig(DIR_RES / "curvas.png", dpi=130); plt.close('all')

modelo.load_state_dict(torch.load(DIR_RES / "mejor_modelo.pt", map_location=DEVICE))
R = evaluar(dl_test)
y, pred = R["y"], R["pred"]
metricas = dict(
    experimento=EXP, config=CFG,
    test_f1_macro=f1_score(y, pred, average="macro"),
    test_balanced_acc=balanced_accuracy_score(y, pred),
    test_acc=accuracy_score(y, pred),
    azar_balanced_acc=1 / len(CLASES),
)
# Subconjunto de los 4 contextos agresivos (comparación orientativa con Prat et al. 2016: BA 61 %, azar 25 %)
ag = [CLASES.index(c) for c in AGRESIVOS]
m = np.isin(y, ag)
pred_ag = np.array(ag)[R["p"][m][:, ag].argmax(1)]
metricas["test_balanced_acc_4_agresivos"] = balanced_accuracy_score(y[m], pred_ag)

if "pe" in R:
    me = R["ye"] != -100
    top3 = np.argsort(-R["pe"][me], 1)[:, :3]
    metricas.update(emisor_n=int(me.sum()), n_emisores=len(EMISORES),
                    emisor_balanced_acc=balanced_accuracy_score(R["ye"][me], R["pe"][me].argmax(1)),
                    emisor_top3=float((top3 == R["ye"][me][:, None]).any(1).mean()),
                    emisor_azar=1 / len(EMISORES))

print(classification_report(y, pred, labels=range(len(CLASES)), target_names=CLASES, digits=3, zero_division=0))
print(json.dumps({k: v for k, v in metricas.items() if k != "config"}, indent=1, default=float))
(DIR_RES / "metricas.json").write_text(json.dumps(metricas, indent=1, default=float))

cm = confusion_matrix(y, pred, labels=range(len(CLASES)), normalize="true")
fig, ax = plt.subplots(figsize=(8, 7))
im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
ax.set_xticks(range(len(CLASES)), CLASES, rotation=45, ha="right"); ax.set_yticks(range(len(CLASES)), CLASES)
for i in range(len(CLASES)):
    for j in range(len(CLASES)):
        ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                color="white" if cm[i, j] > .5 else "black")
ax.set_xlabel("Predicho"); ax.set_ylabel("Real"); ax.set_title(f"Matriz de confusión normalizada ({EXP})")
fig.colorbar(im); plt.tight_layout(); plt.savefig(DIR_RES / "matriz_confusion.png", dpi=130); plt.close('all')

def grad_cam(x):
    '''Grad-CAM de una llamada (audio de 1 s). Devuelve (espectrograma, mapa de calor 128 × 500 normalizado a [0, 1], clase predicha): el mapa marca las zonas que más contribuyen a esa clase.'''
    modelo.eval()
    for p in modelo.backbone.parameters():  # por si el entrenamiento acabó con el backbone congelado
        p.requires_grad_(True)
    S = espectro(x[None].to(DEVICE))
    lc, _, _ = modelo(S, guardar_mapa=True)
    c = lc.argmax(1).item()
    modelo.zero_grad(); lc[0, c].backward()
    A, G = modelo.mapa, modelo.mapa.grad
    cam = F.relu((G.mean((2, 3), keepdim=True) * A).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=S.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return S[0, 0].detach().cpu(), cam.detach().cpu(), c

ds_test = Vocalizaciones(test, False)
fig, axs = plt.subplots(2, 5, figsize=(18, 6))
for ax, cl in zip(axs.flat, CLASES):
    idx = np.where((y == CLASES.index(cl)) & (pred == y))[0]
    if not len(idx):
        ax.set_title(f"{cl}\n(sin aciertos)"); ax.axis("off"); continue
    S, cam, c = grad_cam(ds_test[int(idx[0])][0])
    ax.imshow(S, origin="lower", aspect="auto", cmap="gray")
    ax.imshow(cam, origin="lower", aspect="auto", cmap="jet", alpha=0.4)
    ax.set_title(cl); ax.set_xticks([]); ax.set_yticks([])
plt.suptitle("Grad-CAM: ¿en qué se fija la red? (aciertos en test)")
plt.tight_layout(); plt.savefig(DIR_RES / "grad_cam.png", dpi=130); plt.close('all')

from sklearn.ensemble import RandomForestClassifier

mfcc = torchaudio.transforms.MFCC(sample_rate=SR, n_mfcc=20, melkwargs=dict(
    n_fft=2048, hop_length=256, n_mels=64, f_min=2000, f_max=64000)).to(DEVICE)
def rasgos(d):
    '''Baseline E0: rasgos MFCC de cada llamada (media y desviación de 20 MFCC y de sus deltas, 80 valores).'''
    out = []
    for x, _, _ in torch.utils.data.DataLoader(Vocalizaciones(d, False), batch_size=256,
                                               num_workers=CFG["num_workers"]):
        M = mfcc(x.to(DEVICE)); D = torchaudio.functional.compute_deltas(M)
        out.append(torch.cat([M.mean(2), M.std(2), D.mean(2), D.std(2)], 1).cpu())
    return torch.cat(out).numpy()
Xtr, Xte = rasgos(train), rasgos(test)
rf = RandomForestClassifier(500, class_weight="balanced", n_jobs=-1, random_state=0).fit(Xtr, train["y"])
p_rf = rf.predict(Xte)
base = dict(test_f1_macro=f1_score(test["y"], p_rf, average="macro"),
            test_balanced_acc=balanced_accuracy_score(test["y"], p_rf))
print("E0 (MFCC + RF):", base)
(DIR_RESULTADOS_BASE / "E0").mkdir(parents=True, exist_ok=True)
(DIR_RESULTADOS_BASE / "E0" / "metricas.json").write_text(json.dumps(base, indent=1, default=float))

try:
    from IPython.display import Audio, display
except ImportError:  # ejecución como script
    Audio = display = None

ES = {"Separation": "Separación", "Biting": "Mordisco", "Feeding": "Comida", "Fighting": "Pelea",
      "Grooming": "Acicalado", "Isolation": "Aislamiento (crías)", "Kissing": "Beso",
      "Mating protest": "Protesta de apareamiento", "Threat-like": "Amenaza", "Sleeping": "Durmiendo"}
_n_demo = 0

def demo(indice=None):
    '''Muestra una llamada de test (al azar o la indicada): su audio ralentizado ×10, su espectrograma y las 3 predicciones más probables. Guarda la figura en resultados/E3/demo_<n>.png.'''
    global _n_demo
    i = int(np.random.randint(len(test))) if indice is None else indice
    fila = test.iloc[i]
    x = Vocalizaciones(test, False)[i][0]
    completo, _ = sf.read(RAIZ_DATOS / fila.ruta, dtype="float32")
    if Audio is not None:
        display(Audio(completo, rate=SR // 10))  # ralentizado x10: 128 kHz se reproduce a 12,8 kHz
    modelo.eval()
    with torch.no_grad():
        S = espectro(x[None].to(DEVICE))
        lc, le, _ = modelo(S)
    p = lc.float().softmax(1)[0].cpu().numpy()
    top = np.argsort(-p)[:3]
    real = fila.NombreContexto
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.5), gridspec_kw=dict(width_ratios=[1.6, 1]))
    ax[0].imshow(S[0, 0].cpu(), origin="lower", aspect="auto", cmap="magma")
    ax[0].set_title(f"Llamada de test n.º {i} · contexto real: {ES[real]}"); ax[0].set_xticks([]); ax[0].set_yticks([])
    nombres = [ES[CLASES[k]] for k in top][::-1]
    colores = ["#2f6db5" if CLASES[k] == real else "#d9822b" for k in top][::-1]
    ax[1].barh(nombres, p[top][::-1] * 100, color=colores)
    for j, v in enumerate(p[top][::-1] * 100):
        ax[1].text(v + 1, j, f"{v:.0f} %", va="center")
    ax[1].set_xlim(0, 110); ax[1].set_xlabel("probabilidad (%)")
    acierto = CLASES[top[0]] == real
    ax[1].set_title("Acierto" if acierto else "Fallo", color="#2f6db5" if acierto else "#d9822b")
    plt.tight_layout(); _n_demo += 1
    plt.savefig(DIR_RES / f"demo_{_n_demo}.png", dpi=130); plt.close('all')
    if le is not None and fila.Emitter > 0:
        pe = le.float().softmax(1)[0].cpu().numpy()
        print(f"Emisor real: murciélago {fila.Emitter} · predicho: {EMISORES[int(pe.argmax())]} ({pe.max() * 100:.0f} %)")

demo()

filas = []
for p in sorted(DIR_RESULTADOS_BASE.glob("*/metricas.json")):
    m = json.loads(p.read_text()); m.pop("config", None)
    filas.append({"EXP": p.parent.name, **m})
tabla = pd.DataFrame(filas).set_index("EXP")
cols = [c for c in ["test_f1_macro", "test_balanced_acc", "test_balanced_acc_4_agresivos",
                    "emisor_balanced_acc", "emisor_top3"] if c in tabla]
tabla[cols].round(3)
