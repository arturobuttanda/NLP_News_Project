# Programas y resultados de aprendizaje

El corpus contiene 6,637 noticias: 4,645 train, 996 dev y 996 test. Las dos tareas comparan siete normalizaciones, tres representaciones y siete selecciones de n-gramas. La normalización original del preprocesamiento se conserva.

| Archivo o carpeta | Función y salida |
|---|---|
| Supervisada/programas | Compara Naive Bayes, regresión logística y SVM; analiza errores dev y reajusta el campeón completo con train + dev para evaluar test. |
| Supervisada/resultados | 1,619 experimentos, tres ganadores de familia, campeón general, métricas, predicciones, errores explicados y pipelines. |
| No Supervisada/programas | Compara K-Means, calcula la curva de inercia, adopta k del codo y genera asignaciones e interpretación. |
| No Supervisada/resultados | 1,470 pruebas originales y una configuración final añadida, modelo de nueve grupos, métricas, tamaños, términos, representantes y curvas. |
| requirements.txt | Dependencias fijadas del proyecto. |

El campeón supervisado es LogisticRegression C1590: Macro-F1 test 0.6999 y accuracy 0.7199. El final no supervisado es U0320_K09: nueve grupos, Silhouette dev 0.0549, test 0.0557 y estabilidad ARI media 0.6508. Su grupo residual mayor reúne 2,047 documentos train (44.08 %) y 2,850 del corpus (42.94 %). El codo no garantiza coherencia ni equilibrio.

La representación de K-Means procede del barrido original por Silhouette dev y estabilidad. El codo geométrico de inercia train en k=2..20 fija k=9 sobre esa representación. El mayor Silhouette dev del rango aparece en k=20; no se presenta como óptimo global. Test ya se había evaluado históricamente con k=12 y no constituye un holdout nuevo en esta revisión.

La parte supervisada utiliza directamente sus carpetas numeradas de resultados y conserva train_classifiers.py, error_analysis.py y evaluate_final.py como programas principales. No utiliza un módulo de protocolo, hashes ni checkpoints. No Supervisada conserva su propia organización de corridas y controles. Los README de cada tarea describen los programas y las salidas. La interpretación detallada está en No Supervisada/resultados/03_interpretacion; las curvas de selección, en 04_analisis_k.

No Supervisada contiene tres programas Python: train_kmeans.py (incluye el codo y la publicación final), inspect_results.py y filtro_tematico.py (incluye normalización y transformadores compartidos). Las dependencias se conservan en requirements.txt.
