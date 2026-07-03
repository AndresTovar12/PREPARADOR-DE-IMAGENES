# Preparador de imágenes — LEFAFCASE

Servicio que recibe la foto de una hoja de juego y devuelve:

- **conteos**: pases completos y pases de TD por equipo — medición de tinta en las
  casillas (OpenCV, sin IA, determinista).
- **pedacitos**: recortes JPEG (base64) de cada sección manuscrita, agrandados,
  listos para que un OCR los lea uno por uno.

Endereza la foto usando los 4 cuadros negros de las esquinas de la hoja.

## Endpoints

- `GET /salud` → `{ "ok": true }`
- `POST /leer` → recibe la foto (multipart `foto` o binario crudo) →
  `{ ok, conteos, pedacitos }`

## Correr local

```bash
pip install -r requirements.txt
uvicorn lector:app --host 0.0.0.0 --port 8000
```

## Desplegar (EasyPanel)

App desde este repo con el `Dockerfile`. Escucha en el puerto `8000`.
