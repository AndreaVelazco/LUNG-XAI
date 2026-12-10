import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from . import config
from .schemas import InfoModelo, RespuestaAnalisis

log = logging.getLogger("lungxai")
TIPOS_OK = {"image/png", "image/jpeg"}
FIRMAS = (b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff")   # PNG y JPEG


def create_app(servicio=None) -> FastAPI:
    """Fábrica de la app. En pruebas se inyecta un servicio falso; en producción se carga el modelo real."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if servicio is not None:
            app.state.servicio = servicio
        else:
            from .service import Servicio          # import diferido: torch solo se carga en producción
            app.state.servicio = Servicio(config.MODEL_PATH, umbral_confianza=config.UMBRAL_CONFIANZA)
        yield

    app = FastAPI(title="LungXAI API", version="1.0.0", lifespan=lifespan)
    app.add_middleware(CORSMiddleware, allow_origins=config.CORS_ORIGINS,
                       allow_methods=["GET", "POST"], allow_headers=["*"])

    @app.get("/api/health")
    def health():
        return {"estado": "ok"}

    @app.get("/api/info", response_model=InfoModelo)
    def info():
        return app.state.servicio.info()

    @app.post("/api/analizar", response_model=RespuestaAnalisis)
    def analizar(archivo: UploadFile = File(...),
                 clase_objetivo: Optional[int] = Query(None, ge=0, le=3, description="Clase para el Grad-CAM (por defecto, la predicha)")):
        if archivo.content_type not in TIPOS_OK:
            raise HTTPException(415, "Formato no soportado. Sube una imagen PNG o JPEG.")
        datos = archivo.file.read(config.MAX_UPLOAD_BYTES + 1)
        if len(datos) > config.MAX_UPLOAD_BYTES:
            raise HTTPException(413, f"La imagen supera el límite de {config.MAX_UPLOAD_BYTES // (1024 * 1024)} MB.")
        if not datos:
            raise HTTPException(400, "El archivo está vacío.")
        if not datos.startswith(FIRMAS):
            raise HTTPException(415, "El contenido no es una imagen PNG o JPEG válida.")
        try:
            resultado = app.state.servicio.analizar(datos, clase_objetivo)
        except ValueError as e:                    # imagen ilegible, demasiado pequeña, etc.
            raise HTTPException(400, str(e))
        except Exception:
            log.exception("Error inesperado al analizar la imagen")   # no se registra el contenido de la imagen
            raise HTTPException(500, "Error interno al analizar la imagen.")
        resultado["aviso"] = config.AVISO
        return resultado

    return app


app = create_app()
