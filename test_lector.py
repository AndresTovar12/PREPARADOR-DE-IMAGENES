"""Pruebas del Preparador contra la foto real de la hoja (verdad de campo confirmada).

Verdad de campo (IMG_3486.JPG, U-6 jornada 2):
  lagartijas (izq): pases completos = 6, pases de TD = 3
  camaleones (der): pases completos = 3, pases de TD = 2
"""
import base64
import io
import os

import numpy as np
import pytest
from fastapi.testclient import TestClient

from lector import app

FOTO = "/Users/andrestovar/Desktop/LEFAFCASE/IMG_3486.JPG"

SECCIONES_ESPERADAS = [
    "encabezado",
    "equipo_izq", "equipo_der",
    "qb_izq", "qb_der",
    "segundo_qb_izq", "segundo_qb_der",
    "td6_izq", "pat1_izq", "pat2_izq",
    "td6_der", "pat1_der", "pat2_der",
    "tacleadas_izq", "tacleadas_der",
    "intercepciones_izq", "intercepciones_der",
    "resultado_izq", "resultado_der",
]

client = TestClient(app)


def _leer(path):
    with open(path, "rb") as f:
        return client.post("/leer", files={"foto": ("hoja.jpg", f, "image/jpeg")})


def test_salud():
    r = client.get("/salud")
    assert r.status_code == 200
    assert r.json()["ok"] is True


def test_conteos_exactos_en_foto_real():
    r = _leer(FOTO)
    assert r.status_code == 200, r.text
    c = r.json()["conteos"]
    assert c["izq"]["pases_completos"] == 6
    assert c["izq"]["pases_td"] == 3
    assert c["der"]["pases_completos"] == 3
    assert c["der"]["pases_td"] == 2


def test_pedacitos_completos_y_son_jpeg():
    r = _leer(FOTO)
    assert r.status_code == 200, r.text
    pedacitos = r.json()["pedacitos"]
    secciones = [p["seccion"] for p in pedacitos]
    for s in SECCIONES_ESPERADAS:
        assert s in secciones, f"falta seccion {s}"
    for p in pedacitos:
        raw = base64.b64decode(p["imagen_b64"])
        assert raw[:2] == b"\xff\xd8", f"{p['seccion']} no es JPEG"
        assert len(raw) > 1000, f"{p['seccion']} sospechosamente chico"


def test_imagen_sin_esquinas_da_error_claro():
    import cv2
    blanco = np.full((800, 600, 3), 255, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", blanco)
    r = client.post(
        "/leer",
        files={"foto": ("blanco.jpg", io.BytesIO(buf.tobytes()), "image/jpeg")},
    )
    assert r.status_code == 422
    assert "esquinas" in r.json()["detail"].lower()


def test_foto_comprimida_por_telegram_600px():
    """Telegram comprime a ~600px; debe seguir contando bien tras normalizar."""
    import cv2
    img = cv2.imread(FOTO)
    chica = cv2.resize(img, (600, 800), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", chica, [cv2.IMWRITE_JPEG_QUALITY, 85])
    r = client.post(
        "/leer",
        content=buf.tobytes(),
        headers={"Content-Type": "image/jpeg"},
    )
    assert r.status_code == 200, r.text
    c = r.json()["conteos"]
    assert c["izq"]["pases_completos"] == 6
    assert c["der"]["pases_completos"] == 3


def test_cuerpo_crudo_tambien_funciona():
    """n8n puede mandar el binario directo (sin multipart)."""
    with open(FOTO, "rb") as f:
        r = client.post(
            "/leer",
            content=f.read(),
            headers={"Content-Type": "application/octet-stream"},
        )
    assert r.status_code == 200, r.text
    assert r.json()["conteos"]["izq"]["pases_completos"] == 6
