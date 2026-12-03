"""Experimentos: análisis exploratorio, barrido de validación y evaluación de prueba."""

import time

import pandas as pd

from . import config
from .dificultad import filtrar_por_dificultad
from .metricas import calcular_dice, calcular_hd95, calcular_iou
from .segmentacion import chan_vese_convexo, segmentar_otsu


def evaluar_exploracion(datos, mu=config.MU_EXPLORATORIO, metodo=config.INICIO_EXPLORATORIO):
    """Tabla exploratoria: dificultad y Dice de Otsu y Chan–Vese en las 6 imágenes."""
    datos = filtrar_por_dificultad(datos, dificultad_objetivo=None)
    filas = []
    for dato in datos:
        gt = dato["mascara_roi"]
        pred_o, _ = segmentar_otsu(dato["imagen_roi"])
        pred_c, _ = chan_vese_convexo(dato["imagen_roi"], mu_reg=mu, metodo_inicio=metodo)
        filas.append({
            "imagen": dato["id"],
            "clase": dato["clase"],
            "dificultad": dato["nivel_dificultad"],
            "indice": dato["dificultad_raw"],
            "dice_otsu": calcular_dice(pred_o, gt),
            "dice_cv_exploratorio": calcular_dice(pred_c, gt),
        })
    return pd.DataFrame(filas)


def barrido_validacion(datos_val, valores_mu=config.VALORES_MU,
                       metodos_inicio=config.METODOS_INICIO, verbose=True):
    """Evalúa Chan–Vese para cada (inicialización, mu) en el conjunto de validación.

    Retorna:
        df_validacion: resultados por imagen.
        resumen: promedio y desviación estándar por combinación, ordenado por Dice.
        mejor_metodo, mejor_mu: combinación con mayor Dice promedio
            (empates: orden alfabético de inicialización y menor mu).
    """
    filas = []
    for metodo in metodos_inicio:
        for mu in valores_mu:
            for dato in datos_val:
                inicio = time.perf_counter()
                pred, _ = chan_vese_convexo(dato["imagen_roi"], mu_reg=mu, metodo_inicio=metodo)
                segundos = time.perf_counter() - inicio
                gt = dato["mascara_roi"]
                filas.append({"imagen": dato["id"], "clase": dato["clase"],
                              "inicializacion": metodo, "mu": mu,
                              "dice": calcular_dice(pred, gt), "iou": calcular_iou(pred, gt),
                              "tiempo_s": segundos})
            if verbose:
                print("Completado:", metodo, "mu =", mu)

    df_validacion = pd.DataFrame(filas)
    resumen = (df_validacion.groupby(["inicializacion", "mu"])
               .agg(dice_promedio=("dice", "mean"), dice_std=("dice", "std"),
                    iou_promedio=("iou", "mean"), iou_std=("iou", "std"),
                    tiempo_promedio_s=("tiempo_s", "mean"))
               .reset_index()
               .sort_values(["dice_promedio", "inicializacion", "mu"],
                            ascending=[False, True, True]))
    mejor = resumen.iloc[0]
    return df_validacion, resumen, str(mejor["inicializacion"]), float(mejor["mu"])


def evaluar_metodos(grupo, mu, metodo, verbose=False):
    """Aplica Otsu y Chan–Vese (parámetros fijos) a cada imagen y calcula métricas.

    Retorna:
        df: resultados por imagen y método (Dice, IoU, HD95 en píxeles, tiempo).
        resumen: media y desviación estándar por método.
    """
    filas = []
    for dato in grupo:
        img, gt = dato["imagen_roi"], dato["mascara_roi"]
        inicio = time.perf_counter()
        pred_o, _ = segmentar_otsu(img)
        tiempo_o = time.perf_counter() - inicio
        inicio = time.perf_counter()
        pred_cv, _ = chan_vese_convexo(img, mu_reg=mu, metodo_inicio=metodo)
        tiempo_cv = time.perf_counter() - inicio
        for nombre, pred, segundos in [("Otsu", pred_o, tiempo_o),
                                       ("Chan-Vese", pred_cv, tiempo_cv)]:
            filas.append({"imagen": dato["id"], "clase": dato["clase"], "metodo": nombre,
                          "dice": calcular_dice(pred, gt), "iou": calcular_iou(pred, gt),
                          "hd95": calcular_hd95(pred, gt), "tiempo_s": segundos})
        if verbose:
            print("Evaluada:", dato["id"])

    df = pd.DataFrame(filas)
    resumen = (df.groupby("metodo")
               .agg(dice_promedio=("dice", "mean"), dice_std=("dice", "std"),
                    iou_promedio=("iou", "mean"), iou_std=("iou", "std"),
                    hd95_promedio=("hd95", "mean"), hd95_std=("hd95", "std"),
                    tiempo_promedio_s=("tiempo_s", "mean"))
               .reset_index())
    return df, resumen
