"""Métricas de segmentación: Dice, IoU y HD95.

Todas se calculan respecto de la máscara de referencia de BUSI (GT).
"""

import numpy as np
from scipy.ndimage import distance_transform_edt
from skimage import morphology


def calcular_dice(pred, ref):
    """Coeficiente de Dice entre dos máscaras binarias."""
    pred, ref = np.asarray(pred, bool), np.asarray(ref, bool)
    total = pred.sum() + ref.sum()
    return 1.0 if total == 0 else float(2 * np.logical_and(pred, ref).sum() / total)


def calcular_iou(pred, ref):
    """Índice de Jaccard (IoU) entre dos máscaras binarias."""
    pred, ref = np.asarray(pred, bool), np.asarray(ref, bool)
    union = np.logical_or(pred, ref).sum()
    return 1.0 if union == 0 else float(np.logical_and(pred, ref).sum() / union)


def calcular_hd95(pred, ref):
    """Percentil 95 de distancias bidireccionales entre contornos, en píxeles.

    Retorna NaN si alguna de las dos máscaras no tiene contorno.
    """
    pred, ref = np.asarray(pred, bool), np.asarray(ref, bool)
    borde_pred = pred ^ morphology.binary_erosion(pred)
    borde_ref = ref ^ morphology.binary_erosion(ref)
    if not borde_pred.any() or not borde_ref.any():
        return np.nan
    dist_ref = distance_transform_edt(~borde_ref)
    dist_pred = distance_transform_edt(~borde_pred)
    distancias = np.concatenate([dist_ref[borde_pred], dist_pred[borde_ref]])
    return float(np.percentile(distancias, 95))
