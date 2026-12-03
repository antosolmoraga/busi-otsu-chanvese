"""Pruebas breves. Ejecutar desde la raíz del repositorio con:  python -m pytest -q"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from busiseg.dificultad import calcular_indice_dificultad  # noqa: E402
from busiseg.metricas import calcular_dice, calcular_hd95, calcular_iou  # noqa: E402
from busiseg.segmentacion import chan_vese_convexo  # noqa: E402
from busiseg.verificacion import imagen_sintetica, verificacion_sintetica  # noqa: E402


def test_chan_vese_recupera_disco_sintetico():
    """Misma verificación que se reporta en el informe: Dice > 0,95."""
    res = verificacion_sintetica()
    assert res["dice_cv"] > 0.95


def test_metricas_casos_conocidos():
    a = np.zeros((10, 10), bool)
    b = np.zeros((10, 10), bool)
    a[:, :5] = True    # 50 píxeles
    b[:, 2:7] = True   # 50 píxeles, 30 en común
    assert calcular_dice(a, a) == 1.0
    assert calcular_iou(a, a) == 1.0
    assert calcular_dice(a, b) == pytest.approx(2 * 30 / 100)
    assert calcular_iou(a, b) == pytest.approx(30 / 70)
    assert calcular_hd95(a, a) == 0.0
    assert np.isnan(calcular_hd95(a, np.zeros_like(a)))


def test_chan_vese_valida_entradas():
    imagen, _ = imagen_sintetica()
    with pytest.raises(ValueError):
        chan_vese_convexo(imagen * 2)          # fuera de [0, 1]
    with pytest.raises(ValueError):
        chan_vese_convexo(imagen, mu_reg=0)    # mu no positivo


def test_indice_dificultad_menor_con_mas_contraste():
    alto, gt = imagen_sintetica(lesion=0.1, fondo=0.9)
    bajo, _ = imagen_sintetica(lesion=0.45, fondo=0.55)
    rng = np.random.default_rng(0)
    ruido = rng.normal(0, 0.05, alto.shape)
    assert calcular_indice_dificultad(alto + ruido, gt) < calcular_indice_dificultad(bajo + ruido, gt)
