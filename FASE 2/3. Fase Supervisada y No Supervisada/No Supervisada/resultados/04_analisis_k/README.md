# Codo y Silhouette de la representación ganadora



Modelo vigente: U0320_K09, k=9.

Codo geométrico: k=9; prominencia=0.1260; definido=True.

Mejor Silhouette dev admisible en este diagnóstico: k=20.

Se utilizaron únicamente train para inercia y dev para Silhouette. Las transformaciones se mantienen fijas y test queda fuera del diagnóstico.

El codo es una heurística geométrica y puede ser débil o ambiguo. No se comparan inercias de representaciones diferentes.

Este análisis no reemplaza el modelo ni sus asignaciones. Si los criterios discrepan, la discrepancia forma parte del resultado y exige revisar interpretabilidad y estabilidad antes de adoptar otro k.

El modelo final ya fue adaptado a k=9 mediante train_kmeans.py. La representación procede del barrido original; el codo fija k y los controles dev verifican su admisibilidad. El análisis presente verifica el modelo vigente; no vuelve a seleccionar usando test.

El mejor Silhouette se encuentra en el extremo superior del rango; no demuestra un óptimo global.

comparacion_modelo_final.tsv contrasta el ganador inicial y el final mediante dev, estabilidad y concentración. El final aumenta la estabilidad, pero reduce Silhouette y concentra el 44.08 % de train en un grupo residual; elegir k por codo no garantiza coherencia temática.
