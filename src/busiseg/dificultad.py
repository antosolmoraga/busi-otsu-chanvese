"""Índice exploratorio de dificultad y selección de casos fáciles.

El índice usa la máscara de referencia (GT): sirve para una comparación
retrospectiva de lesiones ya localizadas y NO es un clasificador clínico.
La selección de casos NO usa las métricas de los algoritmos.
"""

import numpy as np
import pandas as pd
from scipy.ndimage import sobel
from skimage import morphology

from . import config


def calcular_indice_dificultad(imagen, mascara):
    """Índice = 1 / (1 + contraste * gradiente medio en el borde). Menor = más fácil.

    contraste: |media(lesión) - media(fondo)| / desviación estándar del fondo.
    gradiente: magnitud del gradiente de Sobel promediada sobre el borde de la GT.
    """
    img = np.asarray(imagen, dtype=np.float64)
    mask = np.asarray(mascara, bool)
    if not mask.any() or mask.all():
        return np.nan
    contraste = abs(img[mask].mean() - img[~mask].mean()) / (img[~mask].std() + 1e-5)
    grad = np.hypot(sobel(img, axis=0), sobel(img, axis=1))
    borde = mask ^ morphology.binary_erosion(mask)
    grad_borde = float(grad[borde].mean()) if borde.any() else 1e-5
    return float(1.0 / (1.0 + contraste * grad_borde))


def filtrar_por_dificultad(grupo, dificultad_objetivo="Fácil", cuantil_facil=1 / 3):
    """Etiqueta cada elemento como 'Fácil', 'Moderado' o 'Difícil' por terciles del índice.

    Si `dificultad_objetivo` es None, retorna todos los elementos etiquetados.
    """
    if len(grupo) == 0:
        return []

    items = [dict(d) for d in grupo]
    for item in items:
        item["dificultad_raw"] = calcular_indice_dificultad(item["imagen_roi"], item["mascara_roi"])

    indices_validos = [d["dificultad_raw"] for d in items if np.isfinite(d["dificultad_raw"])]
    if len(indices_validos) == 0:
        return items if dificultad_objetivo is None else []

    q_bajo = float(np.quantile(indices_validos, cuantil_facil))
    q_alto = float(np.quantile(indices_validos, 2 * cuantil_facil))

    for item in items:
        val = item["dificultad_raw"]
        if not np.isfinite(val):
            item["nivel_dificultad"] = "Desconocido"
        elif val <= q_bajo:
            item["nivel_dificultad"] = "Fácil"
        elif val <= q_alto:
            item["nivel_dificultad"] = "Moderado"
        else:
            item["nivel_dificultad"] = "Difícil"

    if dificultad_objetivo is None:
        return items
    return [d for d in items if d["nivel_dificultad"] == dificultad_objetivo]


def seleccionar_faciles_por_clase(grupo, cantidad_por_clase=config.N_FACILES_POR_CLASE):
    """Elige las `cantidad_por_clase` imágenes de menor índice en cada clase.

    Los empates se resuelven por image_id. No usa Dice ni IoU.
    """
    seleccionados = []
    detalles = []
    for clase in config.CLASES:
        candidatos = []
        for dato in grupo:
            if dato["clase"] != clase:
                continue
            indice = calcular_indice_dificultad(dato["imagen_roi"], dato["mascara_roi"])
            if np.isfinite(indice):
                candidatos.append((float(indice), dato["id"], dato))

        candidatos.sort(key=lambda x: (x[0], x[1]))
        if len(candidatos) < cantidad_por_clase:
            raise ValueError(f"No hay suficientes imágenes de clase {clase}")

        for indice, identificador, dato in candidatos[:cantidad_por_clase]:
            seleccionados.append(dato)
            detalles.append({"imagen": identificador, "clase": clase,
                             "indice_dificultad": indice})

    return seleccionados, pd.DataFrame(detalles)
