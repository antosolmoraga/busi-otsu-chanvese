"""Verificación del código con un caso cuya respuesta se conoce.

Un disco oscuro sobre fondo claro: la segmentación correcta es el propio disco.
Esta prueba no demuestra desempeño clínico; solo comprueba el algoritmo.
"""

import numpy as np

from .metricas import calcular_dice
from .segmentacion import chan_vese_convexo, segmentar_otsu


def imagen_sintetica(n=96, radio=20, fondo=0.8, lesion=0.2):
    """Imagen n x n con un disco de intensidad `lesion` sobre fondo `fondo`."""
    imagen = np.full((n, n), fondo, dtype=np.float64)
    y, x = np.ogrid[:n, :n]
    gt = (x - n // 2) ** 2 + (y - n // 2) ** 2 <= radio ** 2
    imagen[gt] = lesion
    return imagen, gt


def verificacion_sintetica(mu_reg=0.35):
    """Segmenta la imagen sintética con Chan–Vese y Otsu y calcula su Dice.

    Retorna un diccionario con la imagen, la GT, las predicciones y los Dice.
    """
    imagen, gt = imagen_sintetica()
    pred_cv, _ = chan_vese_convexo(imagen, mu_reg=mu_reg)
    pred_otsu, _ = segmentar_otsu(imagen)
    return {"imagen": imagen, "gt": gt,
            "pred_cv": pred_cv, "pred_otsu": pred_otsu,
            "dice_cv": calcular_dice(pred_cv, gt),
            "dice_otsu": calcular_dice(pred_otsu, gt)}
