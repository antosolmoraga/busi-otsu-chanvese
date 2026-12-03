# Segmentación de lesiones mamarias en ultrasonido (BUSI): Otsu vs. relajación convexa de Chan–Vese

**IBM2101 – Imágenes Biomédicas · Pontificia Universidad Católica de Chile · 2do semestre 2026**

**Integrantes:** Matías Molina, Antonia Moraga, Fernanda Pardo y Maia Viva

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/antosolmoraga/busi-otsu-chanvese/blob/entrega-final/main.ipynb)

## Descripción

Comparamos dos métodos clásicos de segmentación de lesiones mamarias en ecografía sobre el conjunto
público BUSI: el umbral global de **Otsu** y la **relajación convexa del modelo de Chan–Vese** con medias
fijas, resuelta con el algoritmo primal–dual de Chambolle–Pock. El parámetro de regularización `mu` y la
inicialización de las medias (`otsu` o `centro`) se eligen en 8 imágenes de validación. La comparación
principal se hace en 6 imágenes de prueba de baja dificultad (3 benignas y 3 malignas), seleccionadas con
un índice de contraste y fuerza del borde **sin usar las métricas de los algoritmos**; como análisis
complementario se reportan las 12 imágenes de prueba. Las métricas (Dice, IoU y HD95) se calculan
respecto de la máscara de referencia de BUSI, dentro de una región de interés recortada alrededor de ella.

> **Limitaciones:** el recorte ROI y el índice de dificultad usan la máscara de referencia, por lo que la
> evaluación supone que la lesión ya está localizada. La partición es por `image_id` (BUSI no publica
> identificadores de paciente). La muestra es pequeña y la selección de casos fáciles no representa al
> conjunto BUSI completo.

## Cómo ejecutar

1. Abrir el notebook con el botón **Open in Colab** de arriba (apunta a la versión `entrega-final`).
2. Elegir **Entorno de ejecución → Ejecutar todas** (*Runtime → Run all*).

| | |
|---|---|
| Entorno | **CPU** (Colab gratuito). No requiere GPU. |
| Tiempo estimado | ≈ 5 min (la mayor parte es la descarga de BUSI; el cómputo toma < 1 min). |
| Pasos manuales | Ninguno: el notebook clona el repositorio, instala dependencias y descarga los datos. |
| Modelos entrenados | No aplica: no hay entrenamiento ni pesos (no se usa la variable `ENTRENAR`). |

Ejecución local (opcional), desde la raíz del repositorio:

```bash
pip install -r requirements.txt
jupyter notebook main.ipynb      # o bien: python -m pytest -q   (pruebas breves)
```

## Estructura del repositorio

```
.
├── main.ipynb                  notebook principal: llama a src/busiseg y genera todas las figuras y tablas
├── README.md                   este archivo
├── requirements.txt            dependencias y rangos de versiones
├── src/busiseg/
│   ├── __init__.py             paquete del proyecto
│   ├── config.py               semilla, tamaños, particiones, grilla de mu y fuente de datos
│   ├── datos.py                descarga de BUSI, partición, preprocesamiento y recorte ROI
│   ├── segmentacion.py         umbral de Otsu y Chan–Vese convexo (primal–dual)
│   ├── metricas.py             Dice, IoU y HD95
│   ├── dificultad.py           índice de dificultad y selección de casos fáciles
│   ├── experimentos.py         análisis exploratorio, barrido de validación y evaluación de prueba
│   ├── verificacion.py         caso sintético con respuesta conocida
│   └── figuras.py              figuras del informe
├── tests/
│   └── test_verificacion.py    caso sintético, métricas en casos conocidos y validación de entradas
├── datos/
│   ├── LEEME.md                por qué los datos no están en el repositorio
│   └── particion_informe.csv   image_id usados en el informe (verificación de la partición)
└── results/                    figuras (.png) y tablas (.csv) generadas por main.ipynb
```

## Datos

| | |
|---|---|
| Fuente | *Breast Ultrasound Images Dataset* (BUSI), copia pública en Hugging Face: [`MedOtter/BUSI`](https://huggingface.co/datasets/MedOtter/BUSI), split `train` |
| Cita | W. Al-Dhabyani, M. Gomaa, H. Khaled y A. Fahmy, "Dataset of breast ultrasound images", *Data in Brief*, vol. 28, 104863, 2020. DOI: [10.1016/j.dib.2019.104863](https://doi.org/10.1016/j.dib.2019.104863) |
| Licencia | CC BY 4.0 (según la ficha del dataset en Hugging Face) |
| Tamaño | 780 imágenes de ecografía con su máscara (437 benignas, 210 malignas, 133 normales) |
| Usadas | 26 imágenes benignas y malignas: 6 de exploración, 8 de validación y 12 de prueba |
| Obtención | `main.ipynb` las descarga con `datasets.load_dataset("MedOtter/BUSI")`, sin credenciales; verifica el número de imágenes, las columnas y que la partición coincida con `datos/particion_informe.csv`. |
| Preprocesamiento | Escala de grises, normalización a [0, 1], redimensión a 192 × 192 px y recorte ROI con margen de 15 px alrededor de la máscara de referencia. |

## Implementación propia y paquetes usados

**Implementado por el equipo**

| Módulo | Función | Descripción |
|---|---|---|
| `segmentacion.py` | `chan_vese_convexo` | Relajación convexa de Chan–Vese con medias fijas; iteraciones primal–dual con gradiente y divergencia discretos, proyección dual y criterio de detención |
| `segmentacion.py` | `estimar_medias` | Estimación de `c1, c2` por Otsu, región central o cuantiles |
| `segmentacion.py` | `segmentar_otsu` | Segmentación por umbral (envoltorio sobre `threshold_otsu`) |
| `metricas.py` | `calcular_dice`, `calcular_iou`, `calcular_hd95` | Métricas de segmentación |
| `dificultad.py` | `calcular_indice_dificultad`, `filtrar_por_dificultad`, `seleccionar_faciles_por_clase` | Índice de contraste y borde; selección de casos |
| `datos.py` | `particionar`, `preparar_imagen`, `extraer_roi`, `verificar_particion` | Partición sin solapamiento, preprocesamiento y ROI |
| `experimentos.py` | `barrido_validacion`, `evaluar_metodos`, `evaluar_exploracion` | Diseño experimental y tablas |
| `verificacion.py`, `figuras.py` | — | Caso sintético y figuras |

**Paquetes públicos**

| Paquete | Uso |
|---|---|
| `datasets` (Hugging Face) | Descarga de BUSI |
| `numpy` | Arreglos y álgebra numérica |
| `scikit-image` | `threshold_otsu`, `binary_erosion` (bordes), `resize` |
| `scipy` | `distance_transform_edt` (HD95), `sobel` (índice de dificultad) |
| `pandas` | Tablas de resultados y CSV |
| `matplotlib` | Figuras |
| `pillow` | Lectura de imágenes |
| `pytest` | Pruebas en `tests/` |

No se adaptó código de terceros.

## Correspondencia con el informe

| Informe | Contenido | Sección de `main.ipynb` | Archivo en `results/` |
|---|---|---|---|
| Figura 1 | Verificación con imagen sintética | 3. Verificación del código | `verificacion_sintetica.png` |
| Tabla 1 | Casos de baja dificultad seleccionados | 5. Selección de casos | `casos_faciles_seleccionados.csv` |
| Tabla 2 | Barrido de `mu` e inicialización en validación | 6. Validación | `validacion_resumen.csv` (por imagen: `validacion_individual.csv`) |
| Tabla 3 | Otsu vs. Chan–Vese, 6 imágenes de prueba (media ± DE) | 7. Comparación principal | `resumen_prueba.csv` (por imagen: `resultados_individuales.csv`) |
| Tabla 4 | Otsu vs. Chan–Vese, 12 imágenes de prueba | 8. Análisis complementario | `prueba_completa_resumen.csv` (por imagen: `prueba_completa_individual.csv`) |
| Figura 2 | Dice por caso | 9. Figura 2 | `comparacion_dice.png` |
| Figura 3 | Contornos de referencia, Otsu y Chan–Vese | 10. Figura 3 | `comparacion_contornos.png` |
| Anexo | Análisis exploratorio (6 imágenes) | 4. Análisis exploratorio | `exploracion.csv` |
| — | Partición y versiones de la ejecución | 1 y 2 | `particion.csv`, `entorno.txt` |

## Modelos entrenados

No aplica. Ningún método requiere entrenamiento; la única elección de hiperparámetros (`mu` e
inicialización) es un barrido breve en validación que se ejecuta completo en cada corrida.
