# Agrupamiento no supervisado de noticias

El módulo utiliza K-Means sobre el corpus preparado de la Fase 2. Conserva los identificadores y particiones existentes. Las categorías no participan en el ajuste ni en la selección. La normalización compartida del preprocesamiento permanece intacta. La limpieza específica de este módulo también es reutilizada por el supervisado.

## Programas

| Archivo | Función y salida |
|---|---|
| `programas/train_kmeans.py` | Ejecuta el barrido de K-Means, calcula inercia para k=2..20, detecta el codo, verifica cobertura y estabilidad y publica el modelo final, asignaciones, métricas, términos, representantes y gráficas. |
| `programas/filtro_tematico.py` | Contiene limpieza de DOI, encabezados y enlaces; siete variantes de normalización; generación de n-gramas; filtro de rasgos periodísticos y transformadores serializables. Es reutilizado por la clasificación supervisada. |
| `programas/inspect_results.py` | Consulta experimentos, selección, grupos, asignaciones, métricas y análisis del codo sin entrenar. |
| `programas/requirements.txt` | Dependencias fijadas del módulo. |

La normalización específica se encuentra ahora en filtro_tematico.py. La normalización compartida del preprocesamiento permanece intacta.

## Configuraciones

Las siete variantes son `tokenizado_minimo`, `combinado_stop_words`, `combinado_lemas`, `tokenizado_lemas`, `stopwords_lemas`, `solo_stop_words` y `solo_lematizado`. Las cuatro combinadas incluyen limpieza editorial específica; las individuales y el mínimo conservan el texto base para medir su contribución. Las operaciones están definidas en `VARIANTES`; los nombres heredados no implican que todas las variantes tengan la misma limpieza.

Las representaciones son tres: binaria, frecuencia y TF-IDF. Cada una se cruza con unigramas, bigramas, trigramas, unigramas+bigramas, unigramas+trigramas, bigramas+trigramas y los tres órdenes. La combinación 1+3 excluye realmente los bigramas.

El espacio nominal es **7 × 3 × 7 × 2 × 5 = 1,470 configuraciones**: dos espacios (sin SVD y SVD de 100 componentes) y k=4,6,8,10,12. Las **1,619 configuraciones corresponden al supervisado**.

Se intenta ajustar cada configuración, incluso si su cobertura es baja. `status`, `eligible` y `rejection_reason` distinguen ajustes ejecutados, fallos estructurales y candidaturas no admisibles. Los controles de calidad afectan la selección, no recortan la rejilla. El número de filas no se presenta como número de modelos entrenados con éxito.

El vocabulario utiliza min_df=2 y max_df=0.95, sin tope predeterminado de características. TF-IDF usa frecuencia sublineal. El vocabulario y SVD se ajustan solo con train. Se aplica L2 antes de K-Means y de nuevo después de SVD. Las matrices regeneradas son privadas de este módulo. El filtro temático actúa sobre los rasgos después de generar los n-gramas: por ejemplo, descarta year old pero conserva year old patient. No elimina globalmente una palabra de todas las expresiones que la contienen. El campo domain_feature_filter registra su aplicación; todas las siete selecciones de n-gramas se siguen probando.

## Controles de selección

| Control configurable | Valor inicial |
|---|---:|
| Mínimo de grupos elegible para el resultado final | 6 |
| Cobertura mínima en train y dev | 95 % |
| Proporción máxima en un grupo de train o dev | 50 % |
| Tamaño mínimo por grupo de train | Máximo entre 2 y 0.5 % de los representados |
| Grupos vacíos en dev | No admisibles |
| Documentos con indicadores editoriales residuales | Hasta 1 % en train o dev |
| Estabilidad mínima del finalista | ARI medio >=0.30 entre asignaciones de semillas 0,1,2 |

Estos son criterios iniciales documentados, no leyes universales ni una imposición de tamaños iguales. k=4 permanece como comparación, pero el mínimo final de seis responde al alcance solicitado. El barrido elige inicialmente la representación del candidato de mayor Silhouette admisible y estable. La función adoptar_codo de train_kmeans.py conserva esa representación y fija k mediante el codo train de k=2..20, sujeto a los mismos controles de tamaño, cobertura y estabilidad; el final ya no maximiza Silhouette global. Sin candidato admisible se guarda el diagnóstico y no se publica un falso ganador.

Silhouette se calcula con distancia euclídea sobre documentos representados. ARI/NMI frente a categorías son análisis externos. El ARI de estabilidad compara ejecuciones entre sí, sin categorías. La selección se congela antes de transformar y medir test. El modelo se ajusta con train y conserva sus centros para asignar dev/test.

## Resultados

| Archivo o carpeta | Contenido |
|---|---|
| `resultados/corridas/<huella>/manifest.json` | Corpus, hashes, versiones, opciones, particiones, estado, ganador y métricas. |
| `resultados/01_experimentacion/clustering_experiments.tsv` | Configuraciones, cobertura, tamaños, rechazos, estabilidad y exactamente un selected=yes al completar. |
| `resultados/01_experimentacion/limpieza_editorial.tsv` | Auditoría de DOI, frases editoriales y longitudes; no altera el corpus. |
| `resultados/02_asignaciones/clustering_results.tsv` | ID, partición, grupo, configuración y corrida de todas las noticias. -1 significa sin representación, no otro tema. |
| `resultados/03_interpretacion/clustering_metrics.tsv` | Métricas, cobertura y tamaños por train/dev/test. |
| `resultados/03_interpretacion/cluster_interpretation.tsv` y `.md` | Tamaños de train, diez términos de mayor media léxica L2 y dos noticias cercanas al centro en el espacio de K-Means. |
| `resultados/03_interpretacion/contingency_table.txt` | Cruce grupo-categoría de train, solo externo. |
| `resultados/03_interpretacion/pipeline_kmeans.joblib` | Limpieza, n-gramas, vocabulario, L2, SVD opcional y K-Means. Requiere dependencias y el módulo filtro_tematico disponibles al cargarlo. |
| `resultados/03_interpretacion/selected_configuration.json` | Configuración exacta del ganador. |
| `resultados/run_manifest.json` | Identifica la publicación oficial completa. |

Durante el entrenamiento se conservan avances y copias anteriores. La limpieza final solicitada elimina cachés, checkpoints y corridas de depuración después de auditarlos; permanece únicamente la corrida vigente y sus salidas oficiales. Los modelos finales contienen las transformaciones ajustadas y funcionan sin esas cachés. Un entrenamiento nuevo regenera sus archivos de trabajo.

## Análisis complementario de k

Sobre U0320 se calcularon 19 ajustes, de k=2 a k=20. El codo geométrico apunta a k=9 y el mayor Silhouette dev admisible aparece en k=20, el límite del rango. Los criterios no coinciden ni prueban un óptimo global. Se adoptó k=9 como modelo final U0320_K09 mediante train_kmeans.py. Se regeneraron el modelo, asignaciones, métricas y nueve grupos con diez términos y dos representantes cada uno. El registro contiene las 1,470 pruebas originales más el final añadido (1,471 filas), con una sola selección vigente. El manifiesto conserva el ganador previo como procedencia de la representación. Test no interviene en la decisión de k. Los resultados están en resultados/04_analisis_k. El inspector los muestra con analysis-k.


El punto de entrada es `programas/train_kmeans.py`; `--help` describe su interfaz. El inspector dispone de `summary`, `experiments`, `selected`, `cluster` y `assignments`. Los filtros de texto son literales y los límites deben ser positivos.




## Resultado final por codo

Silhouette train: 0.0483; dev: 0.0549; test: 0.0557. Estabilidad ARI media entre semillas: 0.6508. El grupo 6 reúne 2,047 documentos train (44.08 %), 402 dev y 401 test; suma 2,850 noticias (42.94 % del corpus). Es residual y heterogéneo. El codo mejora la estabilidad frente al candidato previo, pero reduce separación y aumenta concentración: no garantiza coherencia. Hay un documento train sin representación (-1), que no es un décimo grupo.

Los centros se ajustan únicamente con train. Las transformaciones, incluido SVD, se reutilizan del ganador original y no se reajustan con dev ni test. Test ya tuvo una evaluación histórica con k=12; el resultado revisado con k=9 se informa con esa limitación. La adopción y sus hashes se registran en adopcion_codo dentro del manifiesto.

Los resultados de 03_interpretacion incluyen revision_clusters.json (interpretación cualitativa), documentos_representativos.tsv (texto completo de los representantes train), representantes_dev.tsv, tamanos_clusters_por_particion.tsv, tamanos_clusters.png y contingencia_clusters_categorias.tsv. Los grupos mixtos y el grupo residual se identifican explícitamente.

Solo se conserva la corrida vigente dentro de resultados/corridas. Esta carpeta contiene las salidas que leen los programas de evaluación y análisis; los manifiestos registran la procedencia y las versiones.

El entrenamiento ejecuta en orden ejecutar_agrupamiento, ejecutar_analisis_k y adoptar_codo; al finalizar vuelve a generar las curvas del modelo vigente. detectar_codo y graficar_codo son funciones internas del mismo archivo. Una corrida completa compatible reutiliza los resultados y conserva la evaluación test.
