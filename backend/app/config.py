import os

# Ruta al checkpoint guardado por el cuaderno: modelo_pulmonar_final_<variante>.pt
MODEL_PATH = os.getenv("MODEL_PATH", "models/modelo_pulmonar_final_pulmones.pt")

# Orígenes permitidos para CORS (separados por coma). Ajusta al dominio real del front en producción.
CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()]

MAX_UPLOAD_BYTES = int(float(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024)
UMBRAL_CONFIANZA = float(os.getenv("UMBRAL_CONFIANZA", "0.60"))   # por debajo se muestra una advertencia

AVISO = ("Prototipo académico de apoyo a la investigación. No es un dispositivo médico y no reemplaza "
         "el diagnóstico de un profesional de la salud.")
