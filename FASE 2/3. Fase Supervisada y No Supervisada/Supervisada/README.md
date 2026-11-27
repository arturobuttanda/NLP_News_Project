# Clasificación supervisada de noticias

El módulo conserva los tres programas principales de la estructura de referencia. Utiliza el corpus existente de 6637 noticias: 4645 train, 996 dev y 996 test. Las etiquetas proceden de las categorías RSS y las particiones no se generan de nuevo

| Archivo | Qué hace | Qué devuelve |
|---|---|---|
| train_classifiers.py | Carga y valida etiquetas, define modelos y representaciones, compara configuraciones y selecciona por Macro-F1 dev | Experimentos, tres ganadores de familia, un campeón, predicciones dev, reportes y tres pipelines ajustados solo con train |
| error_analysis.py | Recupera las predicciones dev del campeón, selecciona casos diversos y añade evidencia léxica y revisión humana | error_analysis.tsv, error_analysis.md y confusion_pairs.tsv |
| evaluate_final.py | Recupera el campeón de experiments.tsv y reajusta todo su pipeline con train+dev antes de evaluar test | Pipeline final, IDs de ajuste, métricas, predicciones, resultados por categoría y matriz de confusión test |
| requirements.txt | Dependencias fijadas del módulo | Entorno necesario para ejecutar los programas |

Los programas leen y escriben directamente en las carpetas numeradas de resultados. No dependen de protocolo_supervisado.py ni necesitan carpetas corridas, hashes o checkpoints. Las funciones compartidas necesarias para cargar el corpus y construir el pipeline residen en train_classifiers.py. Los transformadores textuales continúan en ../No Supervisada/programas/filtro_tematico.py

## Configuraciones

Se cruzan siete normalizaciones, tres representaciones y siete selecciones de n-gramas: 147 perfiles. Por perfil se comparan cuatro alpha de Naive Bayes, tres C de regresión logística y cuatro C de SVM: 1617 configuraciones. Se añaden dos alternativas del mejor SVM con SVD de 100 y 300 componentes: 1619 en total

La búsqueda usa GridSearchCV con PredefinedSplit fijo: train se marca -1 y dev se marca 0. El vocabulario y el IDF se ajustan únicamente con train. refit=False evita el reajuste automático con dev. No se ejecuta una segunda búsqueda desconectada ni se incluye Random Forest

Hay tres filas selected=yes, una por familia, y un único is_champion=True. La selección usa Macro-F1 dev numérico sin redondear. El campeón completo se vuelve a ajustar con train+dev en evaluate_final.py, incluyendo vocabulario, IDF y SVD si corresponde

## Resultados

| Carpeta | Archivos principales |
|---|---|
| 01_experimentacion | experiments.tsv, grid_search_summary.tsv, best_configuration.json, baseline_comparison.tsv |
| 02_metricas_y_predicciones | classification_metrics.tsv, classification_predictions.tsv, per_class_metrics.tsv |
| 03_reportes | Pipelines dev y final, reportes dev/test, confusion_matrices.txt, final_fit.json |
| 04_analisis_errores | error_analysis.tsv, error_analysis.md, confusion_pairs.tsv y revision_manual.json como entrada de revisión |

Accuracy mide aciertos totales; precisión macro, recall macro y Macro-F1 dan igual peso a cada categoría. Los doce errores son ejemplos diversos de dev y sus hipótesis no equivalen a una explicación causal automática

El análisis de errores no reentrena. La evaluación final reutiliza las métricas test existentes si el pipeline, los documentos de ajuste y las referencias guardadas corresponden a la configuración seleccionada. Ejecutar train_classifiers.py inicia una búsqueda nueva; no recupera checkpoints ni da por válida una ejecución por una huella

La carga de etiquetas conserva el primer documento por ID y filtra textos vacíos, categorías vacías o fuera del catálogo y repeticiones posteriores del ID. Imprime los conteos antes y después de la limpieza y resume las particiones existentes sin volver a dividir el corpus
