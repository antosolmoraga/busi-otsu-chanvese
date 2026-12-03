"""Parámetros globales del experimento.

Todos los valores coinciden con los usados para obtener los resultados del informe.
"""

SEMILLA = 42
TAMANO = 192              # lado (en píxeles) al que se redimensiona cada imagen
MARGEN_ROI = 15           # margen extra (en píxeles) alrededor de la región de interés

N_EXPLORACION_POR_CLASE = 3
N_VALIDACION_POR_CLASE = 4
N_PRUEBA_POR_CLASE = 6
N_FACILES_POR_CLASE = 3   # 3 benignas y 3 malignas de prueba

VALORES_MU = [0.02, 0.05, 0.10, 0.35]
METODOS_INICIO = ["otsu", "centro"]

# Parámetros usados en el análisis exploratorio (sección 6 del notebook).
MU_EXPLORATORIO = 0.05
INICIO_EXPLORATORIO = "otsu"

# Fuente pública de los datos (Hugging Face Hub).
DATASET_HF = "MedOtter/BUSI"
DATASET_SPLIT = "train"
# Si se fija un commit del dataset (p.ej., "a1b2c3d"), la descarga queda congelada
# aunque el autor del dataset lo actualice. None = última versión publicada.
DATASET_REVISION = None
N_IMAGENES_BUSI = 780     # 437 benignas, 210 malignas, 133 normales (verificación de integridad)

CLASES = ["benign", "malignant"]
