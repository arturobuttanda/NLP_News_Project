# FASE III: embeddings y BERT en Colab

## Objetivo y estado

Incorporar recuperación semántica y clasificación con BERT al proyecto de
noticias, comparándolas con las mejores referencias de Fase I y Fase II.
Se prepararon código, dos notebooks y el paquete de datos. La generación de
embeddings y el entrenamiento de BERT **no se han ejecutado localmente**.
No hay métricas nuevas de Fase III hasta terminar los notebooks.

La referencia actual usa 6,637 noticias en ambas ramas: diez categorías,
47 fuentes y los mismos IDs. Este flujo sustituye las cifras de 2,157
noticias que aparecen en las guías PDF anteriores.

## Flujo de trabajo

```mermaid
flowchart TD
    S[Entradas actuales: 6,637 noticias] --> P[Validar IDs, categorías, splits y líneas base]
    P --> Z[datos_fase3.zip: datos y código portable]
    Z --> A1[Colab A: descripción original]
    A1 --> A2[MPNet fijo: documentos con chunking L2 y consultas]
    A2 --> A3[Coseno y Top-10 para las 15 consultas]
    A3 --> A4[Evaluador de Fase I: comparación, diferencias y casos]
    A4 --> AZ[resultados_embeddings.zip]
    Z --> B1[Colab B: título + descripción originales]
    B1 --> B2[FT01 y FT02: entrenamiento solo en train]
    B2 --> B3[Seleccionar por Macro-F1 de dev]
    B3 --> B4[BERT nuevo: reentrenar train + dev]
    B4 --> B5[Test una sola vez: métricas, errores y comparación]
    B5 --> BZ[resultados_bert.zip con modelo final]
    AZ --> I[Consola: léxico / semántico / categoría BERT / métricas]
    BZ --> I
    I --> R[Revisar explicaciones y elaborar informe final]
```

Los dos notebooks son independientes: se pueden ejecutar en sesiones
separadas o en la misma carpeta de Drive. El ZIP de datos es común.

## Qué subir a Colab

| Rama | Abrir mediante Archivo > Subir notebook | Subir cuando la celda lo solicite |
| --- | --- | --- |
| A | `1. Embeddings/01_Embeddings_Colab.ipynb` | `datos_fase3.zip` |
| B | `2. BERT/02_BERT_Colab.ipynb` | El mismo `datos_fase3.zip` |

No subir FASE I/II completas, las matrices tradicionales ni los recursos
de clase. No hace falta API key: los modelos elegidos son públicos.

Seleccionar **Entorno de ejecución > Cambiar tipo > GPU**, con una T4 o
superior como configuración recomendada. Para BERT se recomienda una GPU
con unos 16 GB de VRAM, 12 GB de RAM del sistema y al menos 8 GB libres de
disco. Son márgenes de trabajo propuestos, no una garantía de recursos de
Colab. Los notebooks verifican CUDA y PyTorch >= 2.6 antes de calcular.

La primera celda instala Transformers 4.57.1, Sentence Transformers 5.1.2,
Accelerate 1.11.0 y las dependencias declaradas. Se conserva el PyTorch CUDA
del entorno. Si la instalación pide reinicio, reiniciar la sesión antes de
importar esas bibliotecas y continuar con las siguientes celdas.

La opción `USAR_DRIVE=True` conserva archivos ante desconexiones y requiere
montar tu Drive. Sin ella, `/content` es temporal. Es recomendable para BERT.
Si cambia una configuración después de empezar, usar otra
`CARPETA_TRABAJO`; no mezclar resultados de distintas pruebas.

## Entradas reutilizadas

- Fase I: `1. Scrapper/news_raw_corpus.tsv`, corpus normalizado vigente,
  las 15 consultas y los 180 juicios originales, comparación de 18
  configuraciones y ranking del mejor sistema léxico
- El mejor léxico actual es descripción + unigramas + TF-IDF:
  P@10=0.09333, R@10=0.07778, F1@10=0.08485, MRR=0.30778,
  nDCG@10=0.10802; se vuelve a calcular con el evaluador copiado de Fase I
- Fase II: corpus original, `labeled_documents.tsv` como fuente de IDs,
  categorías y splits, predicciones y métricas test del campeón C1590,
  LogisticRegression
- Split conservado: train=4,645; dev=996; test=996. No se vuelve a dividir
- Baseline supervisado test: accuracy=0.71988 y Macro-F1=0.69989;
  el preparador verifica estas métricas contra sus 996 predicciones
- Recursos: la demostración de similitud y el notebook de BERT para
  emociones se adaptan conceptualmente a noticias; no se reutilizan sus
  datos sintéticos, seis emociones ni particiones ajenas al proyecto

## Rama A: embeddings

`sentence-transformers/all-mpnet-base-v2` recibe la descripción original,
sin stop words eliminadas ni lematización, y produce vectores de 768
componentes. Se codifican documentos y consultas con el mismo encoder,
sin fine-tuning, longitud máxima 384 y batch 32. Las descripciones que
superan 384 tokens (~1.6% del corpus) se dividen en ventanas solapadas
(solapamiento de 64 tokens) y sus vectores se promedian con renormalización
L2. Los vectores L2 permiten calcular coseno por producto punto. Se guarda
la revisión exacta del modelo.

Las 71 descripciones vacías conservan su fila y un vector cero, y se
excluyen del ranking semántico; no se sustituyen por títulos. Se registra
el número de chunks usados por documento. Se devuelve un Top-10 distinto
por consulta.

Se conserva el campo y la referencia léxica; no se selecciona un encoder o
campo después de ver el benchmark. Se comparan métricas por consulta,
promedios globales y por dificultad con las definiciones exactas de Fase I.
Los juicios siguen cubriendo 60 documentos; los no juzgados cuentan como
cero. No ampliar qrels después de inspeccionar los resultados semánticos.

Descarga: `resultados_embeddings.zip`, con `resultados/embeddings/` y
`modelos/encoder_embeddings/`. Incluye:

- `embeddings_rankings.tsv`: 150 filas, query_id/document_id/rank/score
- `retrieval_comparison.tsv`: 30 filas con los dos métodos y las cinco métricas
- `retrieval_averages.tsv`: ocho filas, global y tres niveles por método
- Diferencias por consulta y por grupo, tres casos y documentos de evidencia
- Arrays de documentos/consultas, mapa de IDs, política de vacíos,
  truncamiento, GPU, duración, versiones y encoder guardado

Las explicaciones de casos se marcan como pendientes de revisión humana.

## Rama B: BERT

`google-bert/bert-base-uncased` tiene una cabeza de diez clases y se
ajustan sus pesos. Entrada = título + espacio + descripción originales;
la categoría es únicamente y. No usa matrices TF-IDF ni el filtro DOI de
clustering. Tokenización WordPiece con max_length=384 y padding dinámico.

| Experimento | Learning rate | Épocas | Batch | Semilla |
| --- | --- | --- | --- | --- |
| FT01 | 2e-5 | 2 | 16 | 0 |
| FT02 | 3e-5 | 3 | 16 | 0 |

Los dos comienzan desde el mismo checkpoint base, sin continuar uno desde
el otro. AdamW, weight_decay=0.01, warmup_ratio=0.1, scheduler lineal,
fp16 y gradient checkpointing. Este último reduce memoria y es distinto
de los checkpoints de recuperación por época. Si falta memoria, fijar
batch 8 o 4 antes de ambos ajustes en una carpeta de trabajo nueva; no
recortar documentos ni omitir FT02.

Se evalúa `dev` al final de cada época (`eval_strategy="epoch"`,
`load_best_model_at_end=True` por `dev` Macro-F1) y se guarda el historial
por época (`dev_history_FT01.tsv` / `dev_history_FT02.tsv`). Se selecciona
la configuración ganadora por dev Macro-F1; desempates por dev accuracy e
ID. Solo una fila se marca selected=yes. No se consulta test. Tras fijar
la configuración y su mejor época (`effective_epochs`), BERT se reinicializa
y se ajusta con train+dev (5,641 noticias), igualando el alcance del ajuste
final tradicional. Se guardan pesos y tokenizador. Test se predice una sola
vez (registrando también tiempo de inferencia); repetir la celda reutiliza
las predicciones guardadas sin reajustar.

Descarga: `resultados_bert.zip`, con `resultados/bert/` y
`modelos/bert_final/`. Incluye:

- `fine_tuning_experiments.tsv`: dos ajustes documentados y un seleccionado
- `classification_predictions.tsv`: solo las 996 predicciones test finales
- `classification_metrics.tsv`: dos filas dev y una test
- `class_comparison.tsv`: F1, precisión y recall por clase (Fase II vs. BERT)
- Matrices de confusión (conteos, normalizada y comparativa lado a lado)
- `test_inference_timing.json` y `dev_history_FT01.tsv` / `dev_history_FT02.tsv`
- Diferencias globales, resultados pareados por ID, todos los errores,
  cinco representativos y atribución post-hoc `gradient_input_attributions.tsv`
- Configuración seleccionada, cobertura del ajuste, truncamiento,
  dispositivo, versiones, tiempos, pesos finales y tokenizador

Los checkpoints temporales permiten reanudar en la carpeta persistente,
pero se eliminan al terminar cada ajuste y no se empaquetan. Los archivos
de candidatos descartados no sustituyen al modelo final. Los ZIP finales
no contienen cachés ni checkpoints de recuperación.

## Programas y comprobación local

| Archivo en programas/ | Función |
| --- | --- |
| `preparar_colab.py` | Valida entradas reales, une por ID y construye el ZIP sin descargar modelos |
| `utilidades.py` | Lectura/escritura, métricas compartidas y exportación de resultados |
| `embeddings.py` | Codificación en Colab, Top-10 y comparación exacta con Fase I |
| `bert.py` | Dos entrenamientos, selección, refit, test e inferencia |
| `consultar.py` | Recuperación léxica/semántica y clasificación con los modelos finales |

El ZIP incluye copias portables del evaluador de Fase I y de las reglas
léxicas vigentes, sin ejecutar sus scripts de recolección o normalización.
Para reconstruir el paquete después de cambiar el código, desde Proyecto PLN:

```powershell
python -B "FASE 3/programas/preparar_colab.py"
```

La verificación local revisa sintaxis de todas las celdas, conteos, joins,
IDs, splits, fórmulas y formatos con datos de prueba temporales. No es una
validación del rendimiento de BERT ni del funcionamiento real de CUDA.
Los notebooks tienen execution_count=null y outputs vacíos.

## Integración al regresar de Colab

La última sección de BERT incluye una interfaz opcional desactivada por
defecto. Activar `ACTIVAR_INTERFAZ=True` cuando exista también la salida A.
Si ambos notebooks comparten Drive, se reutiliza el índice. En sesiones
separadas la celda solicita `resultados_embeddings.zip`. Se descarga el
modelo spaCy solo para las consultas léxicas. La consola permite alternar
métodos, mostrar Top-10, clasificar una noticia seleccionada o nueva y ver
ambas tablas de métricas.

También se puede usar localmente después de descargar ambas salidas:

```powershell
python -m pip install -r "FASE 3/requirements.txt"
python -m spacy download en_core_web_sm
python "FASE 3/programas/consultar.py" --datos "FASE 3/datos_fase3.zip" --embeddings "FASE 3/resultados_embeddings.zip" --bert "FASE 3/resultados_bert.zip"
```

Para inferencia local debe existir además PyTorch, instalándolo según el
dispositivo disponible. La consola reúne los archivos en `ejecucion/fase3`.
No requiere reentrenar BERT ni generar otra vez los embeddings.

Después de ambas corridas quedan por revisar tres explicaciones de
recuperación, cinco errores test y ejemplos de mejora/no mejora, auditar
las salidas reales y elaborar el informe PDF final con los integrantes.
No se generan conclusiones ficticias en lugar de esa revisión.

## Documentación técnica

- Consigna local: `Recursos/01_news_Stage_III.pdf`
- [MPNet](https://huggingface.co/sentence-transformers/all-mpnet-base-v2)
- [BERT](https://huggingface.co/google-bert/bert-base-uncased)
- [Clasificación con Transformers 4.57.1](https://huggingface.co/docs/transformers/v4.57.1/en/tasks/sequence_classification)
- [Recursos y límites de Colab](https://research.google.com/colaboratory/faq.html)
