# Fase 2: clasificación y agrupamiento de noticias

La fase compara modelos tradicionales de clasificación y K-Means sobre el mismo corpus de 6,637 noticias. El texto de entrada es título + descripción; la categoría RSS es la referencia supervisada. Las particiones existentes son train 4,645, dev 996 y test 996, obtenidas con estratificación y semilla 0.

## Carpetas

| Carpeta | Contenido |
|---|---|
| 1. Recursos | Consigna de Project Stage II y ejemplos de referencia. |
| 2. Preprocesamiento (Scrapper, Normalizacion, Vectorial) | Corpus original, preparación de documentos, normalización compartida y representaciones originales. |
| 3. Fase Supervisada y No Supervisada/Supervisada | Búsqueda de clasificadores, análisis de errores y evaluación final. |
| 3. Fase Supervisada y No Supervisada/No Supervisada | K-Means, limpieza específica, búsqueda, interpretación e inspector. |

La normalización original del preprocesamiento permanece intacta. La limpieza específica ubicada en No Supervisada/programas/filtro_tematico.py es reutilizada por ambas tareas de aprendizaje; las nuevas matrices se almacenan en cachés privadas. La limpieza retira DOI completos y encabezados editoriales, conservando nombres y números con valor temático. Las alternativas mínimas mantienen diferencias deliberadas para funcionar como referencias.

## Configuraciones comparadas

Se cruzan siete normalizaciones, tres representaciones (binaria, frecuencia y TF-IDF) y siete selecciones de n-gramas: 147 perfiles. Las selecciones son unigramas, bigramas, trigramas, 1+2, 1+3, 2+3 y 1+2+3.

El supervisado prueba 147 × (4 alpha de Naive Bayes + 3 C de regresión logística + 4 C de SVM) y dos alternativas SVM con SVD de 100/300 componentes: 1,619 configuraciones. GridSearchCV es la búsqueda principal y utiliza PredefinedSplit con ajuste en train y puntuación en dev, sin reajuste automático. No constituye CV de cinco pliegues. El mejor Macro-F1 dev define un ganador por familia y un campeón global. El pipeline completo del campeón se reajusta con train + dev antes de evaluar test.

K-Means prueba 147 × 2 espacios (sin SVD / SVD 100) × 5 cantidades de grupos (4, 6, 8, 10, 12): 1,470 configuraciones. Utiliza L2 antes de agrupar y después de SVD. La selección usa Silhouette euclídeo en dev, cobertura, tamaños, ausencia de ruido editorial y estabilidad entre semillas. Las categorías solo sirven para ARI/NMI e interpretación externa. K=4 se prueba como referencia; el mínimo final de seis grupos responde al alcance solicitado. n_init=10, init=k-means++ y max_iter=300 permanecen fijos.

Todas las configuraciones se intentan y se registran. Los filtros de selección no omiten ajustes de baja calidad. El vocabulario se aprende exclusivamente de train, con min_df=2, max_df=0.95 y sin tope predeterminado de características. Las transformaciones de test usan la configuración previamente elegida.

## Programas y evidencia


La parte supervisada conserva los tres programas de referencia y utiliza directamente las carpetas numeradas de resultados, sin módulo de protocolo, hashes ni checkpoints. No Supervisada mantiene sus manifiestos y controles propios. Las dependencias están fijadas en requirements.txt y las consultas de resultados no implican otro entrenamiento

Las categorías obtenidas de RSS pueden ser ambiguas. Una distribución equilibrada de grupos no garantiza coherencia temática: la interpretación requiere examinar términos, documentos y temas recurrentes. El informe de auditoría separa comprobaciones técnicas de esas limitaciones.


El final de nueve grupos alcanza Silhouette dev 0.0549 y estabilidad ARI 0.6508. Su grupo residual mayor contiene 44.08 % de train: el codo no garantiza grupos coherentes ni equilibrados. El informe explica esta limitación y la evaluación test histórica previa.

Los programas y las salidas finales están en 3. Fase Supervisada y No Supervisada. La clasificación conserva sus tres etapas principales; train_kmeans.py integra el agrupamiento, el análisis de k y la adopción del codo. Los resultados de cada tarea contienen las tablas, modelos e interpretación correspondientes; los manifiestos registran la procedencia y las versiones.
