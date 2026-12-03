"""busiseg: segmentación de lesiones mamarias en ultrasonido (BUSI).

Comparación entre el umbral de Otsu y la relajación convexa de Chan–Vese
con medias fijas. Proyecto IBM2101 – Imágenes Biomédicas, PUC, 2026-2.
"""

from . import config, datos, dificultad, experimentos, figuras, metricas, segmentacion, verificacion

__all__ = [
    "config",
    "datos",
    "dificultad",
    "experimentos",
    "figuras",
    "metricas",
    "segmentacion",
    "verificacion",
]
