"""Métodos de segmentación: umbral de Otsu y relajación convexa de Chan–Vese.

Convención: True = lesión. Se supone que la lesión es más oscura que el fondo
(lesiones hipoecoicas).
"""

import numpy as np
from skimage.filters import threshold_otsu


def segmentar_otsu(imagen):
    """Umbral global de Otsu. Los píxeles bajo el umbral se marcan como lesión.

    Retorna:
        mascara: máscara binaria (True = lesión).
        umbral: umbral de Otsu calculado.
    """
    umbral = threshold_otsu(imagen)
    return imagen < umbral, float(umbral)


def estimar_medias(img, metodo_inicio="otsu"):
    """Estima las intensidades c1 (lesión) y c2 (fondo), con c1 <= c2.

    Métodos:
        "otsu":      medias de las dos clases del umbral de Otsu.
        "centro":    media del tercio central vs. el resto (supone lesión centrada).
        "cuantiles": media bajo el cuantil 0,25 vs. media sobre el cuantil 0,75.
    """
    if metodo_inicio == "otsu":
        umbral = threshold_otsu(img)
        mascara_inicial = img < umbral
        if not mascara_inicial.any() or mascara_inicial.all():
            raise ValueError("Otsu no pudo separar dos regiones.")
        c1 = img[mascara_inicial].mean()
        c2 = img[~mascara_inicial].mean()

    elif metodo_inicio == "centro":
        # Hipótesis experimental: la lesión está cerca del centro.
        h, w = img.shape
        region_central = np.zeros_like(img, dtype=bool)
        region_central[h // 3:2 * h // 3, w // 3:2 * w // 3] = True
        c1 = img[region_central].mean()
        c2 = img[~region_central].mean()

    elif metodo_inicio == "cuantiles":
        q25 = np.quantile(img, 0.25)
        q75 = np.quantile(img, 0.75)
        c1 = img[img <= q25].mean()
        c2 = img[img >= q75].mean()

    else:
        raise ValueError("Método de inicialización desconocido.")

    # Consideramos que la lesión es más oscura.
    c1, c2 = sorted([c1, c2])
    return float(c1), float(c2)


def chan_vese_convexo(imagen, mu_reg=0.35, max_iter=1000, tol=1e-5, metodo_inicio="otsu"):
    """Segmentación por relajación convexa de Chan–Vese con medias fijas.

    Resuelve, con el algoritmo primal–dual de Chambolle–Pock,

        min_{u in [0,1]}  mu * TV(u) + sum_x u(x) f(x),
        f(x) = (I(x) - c1)^2 - (I(x) - c2)^2,

    donde c1 y c2 se estiman una vez (ver `estimar_medias`) y permanecen fijas.
    La TV se implementa en su forma dual: p = (px, py) restringido a |p| <= mu.

    Retorna:
        mascara_final: máscara binaria u >= 0.5 (True = lesión).
        u: solución continua en [0, 1].
    """
    # 1. Validar la imagen
    img = np.asarray(imagen, dtype=np.float64)
    if img.ndim != 2:
        raise ValueError("Se espera una imagen en escala de grises.")
    if not np.all(np.isfinite(img)):
        raise ValueError("La imagen contiene valores no finitos.")
    if img.min() < 0 or img.max() > 1:
        raise ValueError("La imagen debe estar normalizada entre 0 y 1.")
    if mu_reg <= 0:
        raise ValueError("mu_reg debe ser positivo.")

    # 2. Estimar las intensidades c1 y c2 (fijas durante la optimización)
    c1, c2 = estimar_medias(img, metodo_inicio)

    # 3. Término de datos e inicialización común a todos los métodos
    f = (img - c1) ** 2 - (img - c2) ** 2
    mascara_inicial = f < 0

    # 4. Variables primal y dual
    u = mascara_inicial.astype(np.float64)
    u_bar = u.copy()
    px = np.zeros_like(img)
    py = np.zeros_like(img)
    tau = 0.24
    sigma = 0.24   # tau * sigma * ||grad||^2 <= 0.24^2 * 8 < 1

    # 5. Iteraciones primal–dual
    for _ in range(max_iter):
        u_anterior = u.copy()

        # Gradiente discreto (diferencias hacia adelante, Neumann) de u_bar
        gx = np.zeros_like(u)
        gy = np.zeros_like(u)
        gx[:-1, :] = u_bar[1:, :] - u_bar[:-1, :]
        gy[:, :-1] = u_bar[:, 1:] - u_bar[:, :-1]

        # Ascenso dual y proyección sobre la bola de radio mu_reg
        px += sigma * gx
        py += sigma * gy
        norma = np.sqrt(px ** 2 + py ** 2)
        factor = np.maximum(1.0, norma / mu_reg)
        px /= factor
        py /= factor

        # Divergencia discreta (adjunto negativo del gradiente)
        div_p = np.zeros_like(u)
        div_p[:-1, :] += px[:-1, :]
        div_p[1:, :] -= px[:-1, :]
        div_p[:, :-1] += py[:, :-1]
        div_p[:, 1:] -= py[:, :-1]

        # Descenso primal y proyección sobre [0, 1]
        u = np.clip(u + tau * (div_p - f), 0.0, 1.0)

        # Extrapolación
        u_bar = 2.0 * u - u_anterior

        # Criterio de detención: cambio relativo
        cambio = np.linalg.norm(u - u_anterior)
        referencia = np.linalg.norm(u_anterior) + 1e-12
        if cambio / referencia < tol:
            break

    # 6. Umbralización de la solución relajada
    mascara_final = u >= 0.5
    return mascara_final, u
