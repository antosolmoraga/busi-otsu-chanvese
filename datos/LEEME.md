# datos/

Los datos de BUSI **no** se suben al repositorio: `main.ipynb` los descarga desde Hugging Face.

Esta carpeta solo guarda `particion_informe.csv`: la lista de `image_id` de exploración, validación
y prueba usada en el informe. `main.ipynb` compara la partición obtenida con esta lista y se detiene
si difieren (p.ej., si el dataset en Hugging Face cambió). Se genera copiando `results/particion.csv`
de la ejecución que produjo los resultados del informe.
