"""Preparador LEFAFCASE.

Recibe la foto de una hoja de juego y devuelve:
  - conteos: pases completos y pases de TD por equipo (medición de tinta, sin IA)
  - pedacitos: recortes JPEG (base64) de cada sección manuscrita, listos para OCR

La hoja impresa lleva 4 cuadros negros en las esquinas; con ellos se endereza
la foto a un lienzo fijo de 900x1150, donde cada sección vive en coordenadas
conocidas.
"""
import base64

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request, UploadFile

app = FastAPI(title="Preparador LEFAFCASE")

ANCHO, ALTO = 900, 1150
# La categoría/jornada se escriben ARRIBA de la línea de esquinas; el lienzo
# incluye una franja extra para no decapitarlas.
MARGEN_SUP = 40

# Coordenadas (x0, y0, x1, y1) sobre el lienzo enderezado (ya con margen).
def _m(x0, y0, x1, y1):
    return (x0, y0 + MARGEN_SUP, x1, y1 + MARGEN_SUP)

REJILLAS_PASES = {
    ("izq", "pases_completos"): _m(12, 100, 436, 210),
    ("izq", "pases_td"): _m(12, 262, 320, 356),
    ("der", "pases_completos"): _m(470, 100, 894, 210),
    ("der", "pases_td"): _m(470, 262, 762, 352),
}

SECCIONES = {
    "encabezado": (0, 0, 900, 48 + MARGEN_SUP),
    "equipo_izq": _m(20, 32, 340, 125),
    "equipo_der": _m(462, 24, 780, 118),
    "qb_izq": _m(300, 45, 440, 95),
    "qb_der": _m(760, 34, 898, 88),
    "segundo_qb_izq": _m(12, 388, 452, 568),
    "segundo_qb_der": _m(462, 376, 894, 560),
    "tacleadas_izq": _m(12, 792, 448, 888),
    "tacleadas_der": _m(462, 790, 894, 886),
    "intercepciones_izq": _m(12, 888, 448, 968),
    "intercepciones_der": _m(462, 886, 894, 966),
    "resultado_izq": _m(12, 972, 448, 1078),
    "resultado_der": _m(462, 970, 894, 1076),
}

# Bloque ANOTÓ por equipo: dentro se DETECTAN los 3 renglones de casillas
# (TD-6, 1pt, 2pt) por sus líneas — así no dependen de coordenadas fijas, que
# se desalinean cuando Telegram comprime la foto.
ANOTO_BLOQUE = {
    "izq": _m(14, 618, 305, 768),
    "der": _m(468, 614, 768, 762),
}

ESCALA_PEDACITO = 3  # agrandar recortes: el OCR acierta mucho más en grande
UMBRAL_TINTA = 0.06  # fracción de tinta interior para dar una casilla por marcada
ANCHO_TRABAJO = 960  # normaliza cualquier foto a este ancho antes de detectar esquinas
                     # (Telegram comprime a ~600px; los parámetros se afinaron a 960px)


def _normalizar(img):
    h, w = img.shape[:2]
    if abs(w - ANCHO_TRABAJO) <= 8:
        return img
    escala = ANCHO_TRABAJO / w
    interp = cv2.INTER_AREA if escala < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (ANCHO_TRABAJO, int(h * escala)), interpolation=interp)


def _mascara_hoja(img):
    """Máscara rellena de la hoja (zona clara grande sobre el fondo).

    Otsu separa papel/fondo sin umbral fijo, así aguanta cualquier luz. Devuelve
    None si no hay una hoja que ocupe al menos el 15% del cuadro.
    """
    h, w = img.shape[:2]
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, claro = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    claro = cv2.morphologyEx(claro, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    contornos, _ = cv2.findContours(claro, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contornos:
        return None
    hoja = max(contornos, key=cv2.contourArea)
    if cv2.contourArea(hoja) < 0.15 * w * h:
        return None
    mask = np.zeros((h, w), np.uint8)
    cv2.drawContours(mask, [hoja], -1, 255, -1)
    return mask


def _esquinas(img):
    """Centros de los 4 cuadros negros de las esquinas de la hoja.

    Robusto a foto de celular normal (inclinada, lejos, con sombra, fondo con
    ruido): primero ubica la HOJA y luego busca los cuadros SOLO dentro de ella
    (así el fondo no mete falsos positivos y no hace falta exigir papel blanco
    alrededor, que fallaba con una esquina pegada a sombra). El blackhat resalta
    manchas oscuras aunque estén en penumbra; los tamaños son relativos a la hoja
    (invariante a la distancia).
    """
    h, w = img.shape[:2]
    mask = _mascara_hoja(img)
    if mask is None:
        return None
    area_hoja = cv2.countNonZero(mask)
    interior = cv2.erode(mask, np.ones((9, 9), np.uint8))  # descarta el borde/sombra del papel
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lado = max(31, round(w * 0.06)) | 1  # kernel mayor que un cuadro fiducial
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (lado, lado))
    bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, k)
    _, oscuro = cv2.threshold(bh, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    oscuro = cv2.bitwise_and(oscuro, interior)
    oscuro = cv2.morphologyEx(oscuro, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contornos, _ = cv2.findContours(oscuro, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    puntos = []
    for c in contornos:
        a = cv2.contourArea(c)
        if a < 0.00006 * area_hoja or a > 0.006 * area_hoja:
            continue
        x, y, bw, bh_ = cv2.boundingRect(c)
        if not (0.45 < bw / max(1, bh_) < 2.2 and a / (bw * bh_) > 0.55):
            continue
        puntos.append((x + bw / 2, y + bh_ / 2))
    if len(puntos) < 4:
        return None
    P = np.array(puntos, float)
    tl = P[np.argmin(P[:, 0] + P[:, 1])]
    br = P[np.argmax(P[:, 0] + P[:, 1])]
    tr = P[np.argmax(P[:, 0] - P[:, 1])]
    bl = P[np.argmin(P[:, 0] - P[:, 1])]
    esquinas = np.array([tl, tr, br, bl], np.float32)
    if len({(round(x), round(y)) for x, y in esquinas}) < 4:
        return None  # una esquina no se detectó: dos extremos colapsaron
    if cv2.contourArea(esquinas.reshape(-1, 1, 2)) < 0.15 * w * h:
        return None  # los 4 extremos no forman la hoja (falsos positivos)
    return esquinas


def _enderezar(img):
    src = _esquinas(img)
    if src is None:
        raise HTTPException(
            status_code=422,
            detail="No encontré las 4 esquinas negras de la hoja. "
                   "Toma la foto con la hoja completa y sin tapar las esquinas.",
        )
    dst = np.array([[0, MARGEN_SUP], [ANCHO, MARGEN_SUP],
                    [ANCHO, ALTO + MARGEN_SUP], [0, ALTO + MARGEN_SUP]], np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(img, M, (ANCHO, ALTO + MARGEN_SUP))


def _picos(senal, frac=0.4):
    umbral = senal.max() * frac
    activo = senal > umbral
    centros, i, n = [], 0, len(activo)
    while i < n:
        if activo[i]:
            j = i
            while j < n and activo[j]:
                j += 1
            centros.append((i + j) // 2)
            i = j
        else:
            i += 1
    return centros


def _contar_rejilla(warp, x0, y0, x1, y1):
    """Cuenta casillas con tinta dentro de una rejilla impresa."""
    g = cv2.cvtColor(warp[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    bw = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 25, 10)
    H, W = bw.shape
    vmask = cv2.morphologyEx(bw, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(10, int(H * 0.35)))))
    hmask = cv2.morphologyEx(bw, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (max(12, int(W * 0.35)), 1)))
    xs = _picos(vmask.sum(0).astype(float))
    ys = _picos(hmask.sum(1).astype(float))
    lineas = cv2.bitwise_or(cv2.dilate(vmask, np.ones((3, 3), np.uint8)),
                            cv2.dilate(hmask, np.ones((3, 3), np.uint8)))
    tinta = cv2.bitwise_and(bw, cv2.bitwise_not(lineas))

    filas = [(ys[r], ys[r + 1]) for r in range(len(ys) - 1)]
    alturas = [b - a for a, b in filas]
    mediana = np.median(alturas) if alturas else 0
    filas = [(a, b) for a, b in filas if (b - a) >= max(25, 0.5 * mediana)]

    cuenta = 0
    for cy0, cy1 in filas:
        for c in range(len(xs) - 1):
            cx0, cx1 = xs[c], xs[c + 1]
            if cx1 - cx0 < 12:
                continue
            mx, my = int((cx1 - cx0) * 0.2), int((cy1 - cy0) * 0.2)
            interior = tinta[cy0 + my:cy1 - my, cx0 + mx:cx1 - mx]
            if interior.size and interior.mean() / 255.0 > UMBRAL_TINTA:
                cuenta += 1
    return cuenta


def _filas_anoto(warp, x0, y0, x1, y1):
    """Detecta las 3 filas de casillas (td6, 1pt, 2pt) del bloque ANOTÓ.

    Devuelve hasta 3 cajas absolutas (x0, ya, x1, yb), de arriba a abajo. Una fila
    de casillas se reconoce por tener REJILLA (≥8 líneas verticales); así se
    distingue de las franjas de etiqueta (1pt/2pt), que casi no tienen líneas.
    Busca la estructura, no un píxel fijo → robusto a que la foto se desplace.
    """
    g = cv2.cvtColor(warp[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    bw = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV, 25, 10)
    H, W = bw.shape
    vmask = cv2.morphologyEx(bw, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(8, int(H * 0.05)))))
    hmask = cv2.morphologyEx(bw, cv2.MORPH_OPEN,
                             cv2.getStructuringElement(cv2.MORPH_RECT, (max(20, int(W * 0.5)), 1)))
    ys = _picos(hmask.sum(1).astype(float), frac=0.30)
    filas = []
    for i in range(len(ys) - 1):
        a, b = ys[i], ys[i + 1]
        if b - a < 24:  # las franjas de etiqueta son más bajas
            continue
        xs = _picos(vmask[a:b, :].sum(0).astype(float), frac=0.4)
        if len(xs) >= 8:  # rejilla de casillas (la etiqueta sólo tiene ~4 líneas)
            filas.append((x0, y0 + a, x1, y0 + b))
    return filas[:3]


def _pedacito_b64(warp, x0, y0, x1, y1):
    c = warp[y0:y1, x0:x1]
    H, W = c.shape[:2]
    grande = cv2.resize(c, (W * ESCALA_PEDACITO, H * ESCALA_PEDACITO),
                        interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".jpg", grande, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return base64.b64encode(buf).decode()


@app.get("/salud")
def salud():
    return {"ok": True, "servicio": "preparador-lefafcase"}


@app.post("/leer")
async def leer(request: Request, foto: UploadFile | None = None):
    datos = await foto.read() if foto is not None else await request.body()
    if not datos:
        raise HTTPException(status_code=400, detail="No llegó ninguna imagen.")
    img = cv2.imdecode(np.frombuffer(datos, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="El archivo no es una imagen legible.")

    img = _normalizar(img)
    warp = _enderezar(img)

    conteos = {"izq": {}, "der": {}}
    for (lado, stat), caja in REJILLAS_PASES.items():
        conteos[lado][stat] = _contar_rejilla(warp, *caja)

    pedacitos = [
        {"seccion": nombre, "imagen_b64": _pedacito_b64(warp, *caja)}
        for nombre, caja in SECCIONES.items()
    ]

    # ANOTÓ: detecta las 3 filas (td6, 1pt, 2pt) por su rejilla y recorta cada
    # fila completa. Un renglón con contenido lo lee limpio; las filas se
    # identifican por estructura, así no se desalinean con la foto de Telegram.
    for lado, (bx0, by0, bx1, by1) in ANOTO_BLOQUE.items():
        filas = _filas_anoto(warp, bx0, by0, bx1, by1)
        for k, stat in enumerate(("td6", "pat1", "pat2")):
            if k < len(filas):
                pedacitos.append({
                    "seccion": f"{stat}_{lado}",
                    "imagen_b64": _pedacito_b64(warp, *filas[k]),
                })

    return {"ok": True, "conteos": conteos, "pedacitos": pedacitos}
