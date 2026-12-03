"""Descarga, partición y preprocesamiento de BUSI.

La partición se hace por `image_id` (BUSI no publica identificadores de paciente,
por lo que no se puede garantizar independencia por paciente).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from skimage.transform import resize

from . import config

COLUMNAS_REQUERIDAS = {"image_id", "class_label", "image", "mask"}


# ---------------------------------------------------------------------------
# Descarga
# ---------------------------------------------------------------------------
def cargar_busi(nombre=config.DATASET_HF, split=config.DATASET_SPLIT,
                revision=config.DATASET_REVISION, semilla=config.SEMILLA):
    """Descarga BUSI desde Hugging Face, verifica columnas y conserva solo lesiones.

    Retorna:
        dataset: conjunto completo descargado.
        dataset_lesiones: solo benignas y malignas, mezcladas con semilla fija.
    """
    from datasets import load_dataset  # importación local: los tests no la necesitan

    dataset = load_dataset(nombre, split=split, revision=revision)
    columnas = set(dataset.column_names)
    faltan = COLUMNAS_REQUERIDAS - columnas
    assert not faltan, f"Faltan columnas en el dataset: {faltan}"

    dataset_lesiones = dataset.filter(lambda x: x["class_label"] in config.CLASES)
    dataset_lesiones = dataset_lesiones.shuffle(seed=semilla)
    return dataset, dataset_lesiones


def conteo_por_clase(dataset):
    """Número de imágenes por clase (para verificar la integridad de la descarga)."""
    return pd.Series(list(dataset["class_label"])).value_counts().sort_index()


# ---------------------------------------------------------------------------
# Partición
# ---------------------------------------------------------------------------
def particionar(dataset_lesiones,
                n_exploracion=config.N_EXPLORACION_POR_CLASE,
                n_validacion=config.N_VALIDACION_POR_CLASE,
                n_prueba=config.N_PRUEBA_POR_CLASE):
    """Separa exploración, validación y prueba, por clase y sin solapamiento.

    Exploración: primeras `n_exploracion` imágenes de cada clase en el orden mezclado.
    Validación y prueba: de las restantes, las primeras `n_validacion` de cada clase
    van a validación y las `n_prueba` siguientes a prueba.
    """
    seleccion = []
    conteo = {c: 0 for c in config.CLASES}
    for ejemplo in dataset_lesiones:
        clase = ejemplo["class_label"]
        if conteo[clase] < n_exploracion:
            seleccion.append(ejemplo)
            conteo[clase] += 1
        if all(n == n_exploracion for n in conteo.values()):
            break

    ids_exploracion = {e["image_id"] for e in seleccion}
    validacion, prueba = [], []
    for clase in config.CLASES:
        disponibles = [
            e for e in dataset_lesiones
            if e["class_label"] == clase and e["image_id"] not in ids_exploracion
        ]
        validacion.extend(disponibles[:n_validacion])
        prueba.extend(disponibles[n_validacion:n_validacion + n_prueba])

    n_clases = len(config.CLASES)
    ids_val = {e["image_id"] for e in validacion}
    ids_prueba = {e["image_id"] for e in prueba}
    assert (len(seleccion), len(validacion), len(prueba)) == (
        n_clases * n_exploracion, n_clases * n_validacion, n_clases * n_prueba)
    assert len(ids_exploracion) == len(seleccion)
    assert len(ids_val) == len(validacion) and len(ids_prueba) == len(prueba)
    assert not (ids_exploracion & ids_val or ids_exploracion & ids_prueba or ids_val & ids_prueba), \
        "Hay imágenes repetidas entre particiones"
    return seleccion, validacion, prueba


def tabla_particion(exploracion, validacion, prueba):
    """DataFrame con el image_id, la clase y la partición de cada imagen usada."""
    filas = []
    for nombre, grupo in [("exploracion", exploracion), ("validacion", validacion),
                          ("prueba", prueba)]:
        for e in grupo:
            filas.append({"particion": nombre, "image_id": e["image_id"],
                          "clase": e["class_label"]})
    return pd.DataFrame(filas)


def verificar_particion(df_particion, ruta_esperada):
    """Compara la partición obtenida con la guardada en el repositorio.

    Si el archivo esperado no existe, solo avisa (no detiene la ejecución).
    """
    ruta_esperada = Path(ruta_esperada)
    if not ruta_esperada.exists():
        print(f"Aviso: no existe {ruta_esperada}; se omite la comparación de la partición.")
        return None
    esperada = pd.read_csv(ruta_esperada)
    columnas = ["particion", "image_id", "clase"]
    a = df_particion[columnas].astype(str).reset_index(drop=True)
    b = esperada[columnas].astype(str).reset_index(drop=True)
    assert a.equals(b), (
        "La partición obtenida no coincide con la del informe. "
        "Es posible que el dataset en Hugging Face haya cambiado.")
    print("Partición idéntica a la usada en el informe.")
    return True


# ---------------------------------------------------------------------------
# Preprocesamiento
# ---------------------------------------------------------------------------
def preparar_imagen(ejemplo, tamano=config.TAMANO):
    """Escala de grises, normalización a [0, 1] y redimensión de imagen y GT."""
    imagen = np.asarray(ejemplo["image"].convert("L"), dtype=np.float32) / 255.0
    mascara = np.asarray(ejemplo["mask"].convert("L")) > 0
    imagen = resize(imagen, (tamano, tamano), order=1,
                    preserve_range=True, anti_aliasing=True)
    mascara = resize(mascara.astype(float), (tamano, tamano), order=0,
                     preserve_range=True, anti_aliasing=False) > 0.5
    return imagen.astype(np.float32), mascara


def extraer_roi(imagen, mascara, margen=config.MARGEN_ROI):
    """ROI rectangular alrededor de la GT, con margen. Requiere localización conocida."""
    filas, cols = np.where(mascara)
    if len(filas) == 0:
        raise ValueError("La máscara de referencia no contiene lesión")
    r0 = max(int(filas.min()) - margen, 0)
    r1 = min(int(filas.max()) + margen + 1, imagen.shape[0])
    c0 = max(int(cols.min()) - margen, 0)
    c1 = min(int(cols.max()) + margen + 1, imagen.shape[1])
    return imagen[r0:r1, c0:c1], mascara[r0:r1, c0:c1], (r0, r1, c0, c1)


def preparar_grupo(ejemplos):
    """Aplica preprocesamiento y recorte ROI a una lista de ejemplos de BUSI."""
    salida = []
    for e in ejemplos:
        imagen, mascara = preparar_imagen(e)
        roi, mascara_roi, bbox = extraer_roi(imagen, mascara)
        assert roi.shape == mascara_roi.shape
        salida.append({"id": e["image_id"], "clase": e["class_label"],
                       "imagen": imagen, "mascara": mascara,
                       "imagen_roi": roi, "mascara_roi": mascara_roi, "bbox_roi": bbox})
    return salida
