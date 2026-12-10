"""Servicio de inferencia de LungXAI.

El preprocesamiento replica EXACTAMENTE el del cuaderno de entrenamiento (leer_cxr + tf_eval):
gris -> resize 224 -> CLAHE(2.0, 8x8) -> máscara pulmonar (si la variante es 'pulmones') -> 3 canales -> normalización ImageNet.
Cualquier cambio aquí debe reflejarse en el cuaderno (y viceversa); la prueba DAT-09 lo verifica.
"""
import base64
import threading
import time

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

IMG_SIZE = 224
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]
AREA_MINIMA = 0.05          # máscara con < 5 % del área = segmentación fallida
NOMBRES = {0: "Normal", 1: "COVID-19", 2: "Tuberculosis", 3: "Neumonía"}


def construir_arquitectura(nombre: str, n_clases: int = 4, dropout: float = 0.3):
    """Misma cabeza que `construir_modelo` del cuaderno, pero sin descargar pesos de ImageNet (se cargan del checkpoint)."""
    if nombre == "densenet121":
        m = models.densenet121(weights=None)
        m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.classifier.in_features, n_clases))
        return m, m.features[-1]
    if nombre == "resnet50":
        m = models.resnet50(weights=None)
        m.fc = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.fc.in_features, n_clases))
        return m, m.layer4[-1]
    if nombre == "efficientnet_b0":
        m = models.efficientnet_b0(weights=None)
        m.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(m.classifier[1].in_features, n_clases))
        return m, m.features[-1]
    raise ValueError(f"Arquitectura desconocida: {nombre}")


def _png_data_url(rgb_uint8: np.ndarray) -> str:
    ok, buf = cv2.imencode(".png", cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("No se pudo codificar la imagen")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


class Servicio:
    def __init__(self, model_path: str, device: str | None = None, umbral_confianza: float = 0.60):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.umbral = umbral_confianza
        ck = torch.load(model_path, map_location=self.device, weights_only=True)
        self.nombre_modelo = ck["modelo"]
        self.variante = ck.get("variante", "pulmones")          # checkpoints antiguos sin 'variante'
        self.usar_mascara = self.variante == "pulmones"
        self.modelo, capa = construir_arquitectura(self.nombre_modelo)
        self.modelo.load_state_dict(ck["estado"])
        self.modelo.to(self.device).eval()
        for p in self.modelo.parameters():
            p.requires_grad_(True)                               # Grad-CAM necesita gradientes
        self.cam = GradCAM(model=self.modelo, target_layers=[capa])
        self.tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
        self.lock = threading.Lock()                             # los hooks de Grad-CAM no son thread-safe

        self.seg = None
        if self.usar_mascara:
            import torchxrayvision as xrv                         # descarga los pesos la primera vez (requiere internet)
            self._xrv = xrv
            self.seg = xrv.baseline_models.chestx_det.PSPNet().to(self.device).eval()
            self.idx_pulmones = [self.seg.targets.index("Left Lung"), self.seg.targets.index("Right Lung")]

    # ---------------------------------------------------------------- preprocesamiento
    def _mascara(self, gris: np.ndarray):
        x = self._xrv.datasets.normalize(cv2.resize(gris, (512, 512)), 255)
        x = torch.from_numpy(x).float()[None, None].to(self.device)
        with torch.no_grad():
            p = torch.sigmoid(self.seg(x))[0, self.idx_pulmones]
        m = (p > 0.5).any(0).cpu().numpy().astype(np.uint8)
        m = cv2.dilate(m, np.ones((15, 15), np.uint8))           # margen para no cortar el borde pulmonar
        m = cv2.resize(m, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_NEAREST)
        ok = m.mean() >= AREA_MINIMA
        return (m if ok else np.ones_like(m)), ok

    def _preprocesar_gris(self, gris: np.ndarray):
        img = cv2.resize(gris, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
        img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
        mascara, ok = np.ones((IMG_SIZE, IMG_SIZE), np.uint8), True
        if self.usar_mascara:
            mascara, ok = self._mascara(gris)
            img = img * mascara                                  # fuera de los pulmones = negro
        return Image.fromarray(np.stack([img] * 3, axis=-1)), mascara, ok

    @staticmethod
    def _decodificar(datos: bytes) -> np.ndarray:
        gris = cv2.imdecode(np.frombuffer(datos, np.uint8), cv2.IMREAD_GRAYSCALE)
        if gris is None:
            raise ValueError("No se pudo leer la imagen. Verifica que el archivo no esté dañado.")
        if min(gris.shape) < 64:
            raise ValueError("La imagen es demasiado pequeña (mínimo 64×64 píxeles).")
        return gris

    # ---------------------------------------------------------------- API pública
    def info(self) -> dict:
        return {"modelo": self.nombre_modelo, "variante": self.variante, "clases": NOMBRES,
                "dispositivo": self.device.type, "segmentacion_pulmonar": self.usar_mascara,
                "umbral_confianza": self.umbral}

    def analizar(self, datos: bytes, clase_objetivo: int | None = None) -> dict:
        t0 = time.perf_counter()
        gris = self._decodificar(datos)
        with self.lock:
            pil, mascara, mascara_ok = self._preprocesar_gris(gris)
            x = self.tf(pil).unsqueeze(0).to(self.device)
            t1 = time.perf_counter()
            with torch.no_grad():
                probs = torch.softmax(self.modelo(x).float(), dim=1)[0].cpu().numpy()
            idx = int(probs.argmax())
            objetivo = idx if clase_objetivo is None else int(clase_objetivo)
            t2 = time.perf_counter()
            mapa = self.cam(input_tensor=x, targets=[ClassifierOutputTarget(objetivo)])[0]
        mapa = mapa * mascara                                    # sin derrame del mapa fuera de los pulmones
        base = np.array(pil)
        overlay = show_cam_on_image(base.astype(np.float32) / 255.0, mapa, use_rgb=True)
        t3 = time.perf_counter()

        advertencias = []
        if not mascara_ok:
            advertencias.append("No se detectaron los pulmones con claridad: la imagen podría no ser una radiografía de tórax "
                                "o tener una orientación/calidad inusual. Interpreta el resultado con mucha cautela.")
        if probs.max() < self.umbral:
            advertencias.append(f"Confianza baja (menos de {self.umbral:.0%}). El modelo no está seguro de este caso.")
        if objetivo != idx:
            advertencias.append(f"El mapa de calor se generó para «{NOMBRES[objetivo]}», no para la clase predicha.")

        ms = lambda a, b: round((b - a) * 1000, 1)
        return {
            "clase": NOMBRES[idx], "indice": idx, "confianza": round(float(probs[idx]), 4),
            "probabilidades": {NOMBRES[i]: round(float(p), 4) for i, p in enumerate(probs)},
            "clase_gradcam": NOMBRES[objetivo],
            "entrada_png": _png_data_url(base), "gradcam_png": _png_data_url(overlay),
            "advertencias": advertencias,
            "tiempos_ms": {"preprocesamiento": ms(t0, t1), "inferencia": ms(t1, t2), "gradcam": ms(t2, t3), "total": ms(t0, t3)},
            "modelo": self.nombre_modelo, "variante": self.variante,
        }

    # ---------------------------------------------------------------- ganchos para las pruebas del cuaderno
    def preprocesar_ruta(self, ruta: str) -> torch.Tensor:
        """Tensor 3×224×224 tal como entra al modelo (para DAT-09)."""
        with open(ruta, "rb") as f:
            pil, _, _ = self._preprocesar_gris(self._decodificar(f.read()))
        return self.tf(pil)

    def predecir_ruta(self, ruta: str) -> np.ndarray:
        """Vector de 4 probabilidades (para MOD-13)."""
        x = self.preprocesar_ruta(ruta).unsqueeze(0).to(self.device)
        with self.lock, torch.no_grad():
            return torch.softmax(self.modelo(x).float(), dim=1)[0].cpu().numpy()
