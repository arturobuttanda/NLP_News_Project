# Benchmark de recuperación de noticias

El motor trabaja con las 6,637 noticias del corpus normalizado de Fase I,
diez categorías y 47 fuentes. Recupera documentos por similitud coseno;
la categoría no se utiliza para construir el ranking.

## Entradas

- `../2. Normalizacion/resultados/processed/news_normalized_corpus.tsv`:
  título y descripción normalizados, con los IDs originales
- `../2. Normalizacion/data/raw/news_raw_corpus.tsv`: textos y metadatos
  originales para mostrar resultados, alineados por ID
- `data/queries.tsv`: las 15 consultas originales, cinco por dificultad
- `data/qrels.tsv`: los 180 juicios originales sobre 60 documentos; no se
  amplían ni se modifican al aumentar el corpus
- `data/criteria.tsv`, `judgments_review.tsv` y `judgment_candidates.tsv`:
  criterios y material de revisión; los candidatos no sustituyen qrels

## Programas

- `main.py`: consola, consultas libres y barrido de configuraciones
- `codigo/vector_space_models.py`: genera las seis matrices combinadas
  de unigramas y bigramas para ambos campos y tres representaciones
- `codigo/information_retrieval.py`: normaliza consultas con las mismas
  reglas del corpus, carga o construye modelos y devuelve el Top-10
- `codigo/evaluate_benchmark.py`: produce rankings, textos recuperados,
  consultas normalizadas y métricas globales, por consulta y por dificultad
- `codigo/evaluate_ir_metrics.py`: calcula P@10, R@10, F1@10, RR y nDCG@10
- `codigo/build_report.py`: lee las tablas activas y genera el informe PDF,
  su versión Markdown y las distribuciones por categoría y fuente
- `codigo/benchmark.py`: ejecutor por lotes alternativo; esta corrida usa
  `main.py` y no conserva manifiestos ni evidencia de ejecuciones antiguas

## Configuraciones y ejecución

La corrida completa evalúa 18 configuraciones: dos campos (`title`,
`description`) por tres opciones (`unigram`, `bigram`, `both`) por tres
representaciones (`frequency`, `binary`, `tfidf`). `both` en el comando
benchmark recorre las tres opciones de n-gramas. Cada configuración produce
150 resultados: quince consultas por diez documentos.

Desde la carpeta FASE 1:

```powershell
python -B "2. Normalizacion/codigo/normalize_corpus.py"
python -B "3. Benchmark/codigo/vector_space_models.py"
python -B "3. Benchmark/main.py" benchmark --content all --representation all
python -B "3. Benchmark/codigo/build_report.py"
```

## Resultados

`resultados/comparison.tsv` contiene los 18 promedios, con columnas
`content`, `feature`, `representation`, `P@10`, `R@10`, `F1@10`, `RR` y
`nDCG@10`. Se ordena por nDCG@10 y P@10; el resto de empates se resuelve por
nombre. Esa elección describe el benchmark y no equivale a una validación
en un conjunto independiente.

Cada configuración de descripción se guarda en
`resultados/<feature>/<representation>/`. Para títulos se usa
`resultados/title/<feature>/<representation>/`. Cada carpeta contiene:

- `rankings.tsv`: query_id, document_id, rank y score; 150 filas
- `evaluation_results.tsv`: las cinco métricas de cada consulta; 15 filas
- `summary_metrics.tsv`: promedios globales; RR promedio equivale a MRR
- `difficulty_summary.tsv`: promedios de los tres niveles
- `normalized_queries.tsv`: consulta original, versión normalizada, tiempo
  y tamaño del vocabulario
- `query_results.tsv`: ranking con título, descripción, fuente y URL

`resultados/rankings.tsv` y `evaluation_results.tsv` son copias de la mejor
configuración de la corrida completa. `REPORT_STAGE_1.md` e
`informe_resultados.pdf` explican los resultados activos, incluyendo las
cinco consultas de mejor y peor desempeño relativo.
`category_distribution.tsv` y `source_distribution.tsv` describen el corpus.

`resultados/models/title/` y `models/description/` conservan los paquetes
PKL con vectorizador y matriz para las 18 configuraciones. Para las seis
combinaciones de unigramas+bigramas también se exportan por separado el
vectorizador y la matriz. Todas las matrices tienen 6,637 filas.

## Evaluación e interpretación

Se considera relevante un documento con relevance mayor que cero. nDCG
usa ganancias 2^relevance - 1. RR busca el primer relevante dentro de Top-10;
su media se reporta como MRR. Las puntuaciones se ordenan con precisión
completa y los empates conservan el orden del corpus.

Los documentos no juzgados cuentan como cero para el evaluador. Las
consultas comparten juicios por tema y no son independientes. Al ampliar
a 6,637 noticias puede haber resultados pertinentes sin juicio: una caída
en métricas no demuestra por sí sola una recuperación semánticamente peor.

Las salidas previas de 2,157 noticias y la evidencia histórica se eliminaron
antes de regenerar esta corrida. No se conservan modelos anteriores,
reportes antiguos ni cachés como parte de los resultados actuales.
