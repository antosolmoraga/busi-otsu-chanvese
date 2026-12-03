"""Figuras del informe. Todas usan la misma escala de intensidades [0, 1]."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .metricas import calcular_dice
from .segmentacion import chan_vese_convexo, segmentar_otsu


def _guardar(fig, ruta, dpi):
    if ruta is not None:
        Path(ruta).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(ruta, dpi=dpi, bbox_inches="tight")


def figura_verificacion_sintetica(resultado, ruta=None, dpi=250):
    """Imagen sintética, máscara esperada y segmentación de Chan–Vese."""
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
    paneles = [resultado["imagen"], resultado["gt"], resultado["pred_cv"]]
    titulos = ["Imagen sintética", "Máscara esperada",
               f"Chan–Vese (Dice = {resultado['dice_cv']:.3f})"]
    for ax, im, titulo in zip(axes, paneles, titulos):
        ax.imshow(im, cmap="gray", vmin=0, vmax=1)
        ax.set_title(titulo)
        ax.axis("off")
    fig.tight_layout()
    _guardar(fig, ruta, dpi)
    return fig


def figura_dice_por_caso(df_prueba, ruta=None, dpi=300):
    """Barras de Dice por imagen para Otsu y Chan–Vese."""
    tabla = df_prueba.pivot(index="imagen", columns="metodo", values="dice")
    x = np.arange(len(tabla))
    ancho = 0.38
    fig, ax = plt.subplots(figsize=(13, 5))
    ax.bar(x - ancho / 2, tabla["Otsu"], ancho, label="Otsu")
    ax.bar(x + ancho / 2, tabla["Chan-Vese"], ancho, label="Chan–Vese")
    ax.set_xticks(x)
    ax.set_xticklabels(tabla.index, rotation=45, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Coeficiente Dice (adimensional)")
    ax.set_xlabel("Imagen BUSI")
    ax.set_title(f"Segmentación sobre el conjunto de prueba filtrado (n = {len(tabla)})")
    ax.legend()
    fig.tight_layout()
    _guardar(fig, ruta, dpi)
    return fig


def figura_contornos(datos_prueba_faciles, mu, metodo, ruta=None, dpi=300,
                     n_benignas=2, n_malignas=1):
    """Contornos de la referencia, Otsu y Chan–Vese sobre casos de la comparación principal.

    Se toman las primeras `n_benignas` y `n_malignas` de la selección (sin usar Dice).
    """
    casos = ([d for d in datos_prueba_faciles if d["clase"] == "benign"][:n_benignas]
             + [d for d in datos_prueba_faciles if d["clase"] == "malignant"][:n_malignas])
    fig, axes = plt.subplots(len(casos), 3, figsize=(12, 3 * len(casos)),
                             constrained_layout=True, squeeze=False)
    titulos = ["Referencia BUSI", "Otsu", "Chan–Vese"]
    colores = ["red", "lime", "deepskyblue"]
    for i, dato in enumerate(casos):
        img, gt = dato["imagen_roi"], dato["mascara_roi"]
        pred_o, _ = segmentar_otsu(img)
        pred_cv, _ = chan_vese_convexo(img, mu_reg=mu, metodo_inicio=metodo)
        for j, (mascara, color) in enumerate(zip([gt, pred_o, pred_cv], colores)):
            ax = axes[i, j]
            ax.imshow(img, cmap="gray", vmin=0, vmax=1)
            ax.contour(mascara.astype(float), levels=[0.5], colors=[color], linewidths=1.6)
            ax.axis("off")
            if i == 0:
                ax.set_title(titulos[j], fontsize=12)
            if j == 0:
                ax.text(-0.05, 0.5, dato["id"], transform=ax.transAxes,
                        rotation=90, va="center", ha="right", fontsize=10)
            else:
                dice = calcular_dice(mascara, gt)
                ax.text(0.5, -0.11, f"Dice = {dice:.3f}", transform=ax.transAxes,
                        ha="center", va="top", fontsize=10)
    _guardar(fig, ruta, dpi)
    return fig
