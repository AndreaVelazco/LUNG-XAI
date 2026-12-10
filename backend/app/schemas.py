from typing import Dict, List, Optional
from pydantic import BaseModel


class Tiempos(BaseModel):
    preprocesamiento: float
    inferencia: float
    gradcam: float
    total: float


class RespuestaAnalisis(BaseModel):
    clase: str
    indice: int
    confianza: float
    probabilidades: Dict[str, float]
    clase_gradcam: str
    entrada_png: str          # data URL: imagen preprocesada (lo que realmente ve el modelo)
    gradcam_png: str          # data URL: superposición Grad-CAM
    advertencias: List[str]
    aviso: str
    tiempos_ms: Tiempos
    modelo: str
    variante: str


class InfoModelo(BaseModel):
    modelo: str
    variante: str
    clases: Dict[int, str]
    dispositivo: str
    segmentacion_pulmonar: bool
    umbral_confianza: Optional[float] = None
