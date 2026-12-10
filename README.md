# LungXAI: API (FastAPI) + front (React)

```
lungxai/
  backend/   API de inferencia (FastAPI + PyTorch + Grad-CAM)
  frontend/  Interfaz web (React + Vite)
```

## 1. Llevar el modelo al backend
Del cuaderno de entrenamiento, descarga de Drive `salidas/modelo_pulmonar_final_pulmones.pt` (o `_completa`) y cópialo a `backend/models/`.
El checkpoint ya incluye la arquitectura y la variante (con/sin segmentación pulmonar), así que el backend se configura solo.

## 2. Backend
```bash
cd backend
python -m venv .venv && source .venv/bin/activate      # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
# opcional: MODEL_PATH=models/modelo_pulmonar_final_pulmones.pt  CORS_ORIGINS=http://localhost:5173
uvicorn app.main:app --port 8000
```
- Documentación interactiva: http://localhost:8000/docs
- `GET /api/health` · `GET /api/info` · `POST /api/analizar` (multipart, campo `archivo`; parámetro opcional `?clase_objetivo=0..3` para el Grad-CAM de otra clase)
- Variables: `MODEL_PATH`, `CORS_ORIGINS`, `MAX_UPLOAD_MB` (10), `UMBRAL_CONFIANZA` (0.60).
- La primera vez, `torchxrayvision` descarga los pesos del segmentador (necesita internet). Si despliegas sin internet, descárgalos antes.
- Usa **un solo worker** de uvicorn por proceso (el modelo y los hooks de Grad-CAM se comparten; hay un candado interno).
- Las imágenes se procesan en memoria: no se guardan ni se registran.

### Pruebas de la API (no necesitan el modelo)
```bash
cd backend && python -m pytest -q tests
```

## 3. Front
```bash
cd frontend
npm install
npm run dev          # http://localhost:5173 (el proxy reenvía /api a localhost:8000)
```
Para producción: `cp .env.example .env`, ajusta `VITE_API_URL` y ejecuta `npm run build` (la carpeta `dist/` es estática).
Recuerda añadir el dominio del front a `CORS_ORIGINS` del backend.

## 4. Conectar con las pruebas del cuaderno (DAT-09 y MOD-13)
En Colab, copia la carpeta `backend/` a Drive y en la celda de configuración de las pruebas:
```python
import sys; sys.path.append('/content/drive/MyDrive/TesisPulmonar/lungxai/backend')
from app.service import Servicio
svc = Servicio(f'{ruta_salida}/modelo_pulmonar_final_{VARIANTE}.pt')
preprocesar_backend = svc.preprocesar_ruta    # DAT-09
predecir_backend = svc.predecir_ruta          # MOD-13
```
Nota: DAT-09 compara contra máscaras guardadas en caché. Si la segmentación del backend difiere en unos pocos píxeles del borde, la diferencia máxima puede superar 1e-5.
