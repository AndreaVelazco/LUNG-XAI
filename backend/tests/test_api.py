"""Pruebas del contrato de la API con un servicio FALSO (no requieren torch ni el modelo)."""
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import config
from app.main import create_app

PROB = {"Normal": 0.02, "COVID-19": 0.91, "Tuberculosis": 0.03, "Neumonía": 0.04}
PNG_1PX = "data:image/png;base64,iVBORw0KGgo="


class ServicioFalso:
    def __init__(self, error=None):
        self.error, self.llamadas = error, []

    def info(self):
        return {"modelo": "densenet121", "variante": "pulmones", "clases": {0: "Normal", 1: "COVID-19", 2: "Tuberculosis", 3: "Neumonía"},
                "dispositivo": "cpu", "segmentacion_pulmonar": True, "umbral_confianza": 0.6}

    def analizar(self, datos, clase_objetivo=None):
        self.llamadas.append((len(datos), clase_objetivo))
        if self.error:
            raise self.error
        return {"clase": "COVID-19", "indice": 1, "confianza": 0.91, "probabilidades": PROB, "clase_gradcam": "COVID-19",
                "entrada_png": PNG_1PX, "gradcam_png": PNG_1PX, "advertencias": [],
                "tiempos_ms": {"preprocesamiento": 1.0, "inferencia": 2.0, "gradcam": 3.0, "total": 6.0},
                "modelo": "densenet121", "variante": "pulmones"}


def imagen(formato="PNG"):
    b = io.BytesIO(); Image.new("L", (128, 128), 120).save(b, format=formato); return b.getvalue()


@pytest.fixture
def falso(): return ServicioFalso()


@pytest.fixture
def client(falso):
    with TestClient(create_app(falso)) as c:
        yield c


def subir(client, datos, tipo="image/png", nombre="rx.png", **params):
    return client.post("/api/analizar", files={"archivo": (nombre, datos, tipo)}, params=params)


def test_health(client):
    assert client.get("/api/health").json() == {"estado": "ok"}


def test_info(client):
    j = client.get("/api/info").json()
    assert j["modelo"] == "densenet121" and j["clases"]["2"] == "Tuberculosis" and j["segmentacion_pulmonar"] is True


@pytest.mark.parametrize("fmt,tipo", [("PNG", "image/png"), ("JPEG", "image/jpeg")])
def test_analizar_ok(client, fmt, tipo):
    r = subir(client, imagen(fmt), tipo)
    assert r.status_code == 200
    j = r.json()
    assert j["clase"] == "COVID-19" and abs(sum(j["probabilidades"].values()) - 1) < 1e-6
    assert j["entrada_png"].startswith("data:image/png;base64,") and j["gradcam_png"].startswith("data:image/png;base64,")
    assert j["aviso"] == config.AVISO and set(j["tiempos_ms"]) == {"preprocesamiento", "inferencia", "gradcam", "total"}


def test_tipo_no_soportado(client):
    assert subir(client, b"hola", "text/plain", "a.txt").status_code == 415


def test_firma_invalida_aunque_diga_png(client, falso):
    assert subir(client, b"esto no es una imagen", "image/png").status_code == 415
    assert falso.llamadas == []                       # nunca llegó al modelo


def test_archivo_vacio(client):
    assert subir(client, b"").status_code in (400, 415)


def test_demasiado_grande(client, monkeypatch):
    monkeypatch.setattr(config, "MAX_UPLOAD_BYTES", 100)
    assert subir(client, imagen()).status_code == 413


def test_falta_archivo(client):
    assert client.post("/api/analizar").status_code == 422


def test_imagen_ilegible_devuelve_400():
    with TestClient(create_app(ServicioFalso(ValueError("No se pudo leer la imagen.")))) as c:
        r = subir(c, imagen())
        assert r.status_code == 400 and "No se pudo leer" in r.json()["detail"]


def test_error_interno_no_filtra_detalles():
    with TestClient(create_app(ServicioFalso(RuntimeError("secreto interno")))) as c:
        r = subir(c, imagen())
        assert r.status_code == 500 and "secreto" not in r.text


@pytest.mark.parametrize("clase,codigo", [(2, 200), (0, 200), (7, 422), (-1, 422)])
def test_clase_objetivo(client, falso, clase, codigo):
    assert subir(client, imagen(), clase_objetivo=clase).status_code == codigo
    if codigo == 200:
        assert falso.llamadas[-1][1] == clase


def test_cors_origen_permitido(client):
    r = client.options("/api/analizar", headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "POST"})
    assert r.headers.get("access-control-allow-origin") == "http://localhost:5173"


def test_cors_origen_no_permitido(client):
    r = client.options("/api/analizar", headers={"Origin": "http://sitio-malo.com", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in r.headers
