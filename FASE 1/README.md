# Proyecto PLN
### - Hernandez Espinoza Ricardo
### - Espinoza Diaz Diana Karen
### - Robles Lozano Byron
### - Saenz Buttanda Hector Arturo
### - Zurita Salinas Diamanda Abigail
El proyecto esta separado en dos areas independientes:

```text
2. Normalizacion/
│   ├── codigo/              # Pipeline y dependencias
│   ├── data/raw/            # Corpus de entrada
│   └── resultados/          # Corpus normalizado
3. Benchmark/
│   ├── codigo/              # Recuperacion, modelos y evaluacion
│   ├── data/                # Consultas y juicios
│   ├── resultados/           # Modelos, rankings y metricas
│   └── main.py               # Punto de entrada del sistema
```

La documentacion especifica de cada etapa se encuentra en
`2. Normalizacion\README.md` y
`3. Benchmark\README.md`. Esos archivos describen las columnas y el
contenido de cada entrada y salida.

## Instalacion

```powershell
pip install -r "2. Normalizacion\codigo\requirements.txt"
python -m spacy download en_core_web_sm
```

El benchmark usa las mismas dependencias y tiene su propia lista en
`3. Benchmark\codigo\requirements.txt`.

## Flujo de trabajo

Desde la carpeta FASE 1:

```powershell
python "2. Normalizacion\codigo\normalize_corpus.py"
python "3. Benchmark\codigo\vector_space_models.py"
python "3. Benchmark\main.py" search --query "artificial intelligence regulation"
python "3. Benchmark\main.py" benchmark --content all --representation all
python "3. Benchmark\codigo\build_report.py"
```

La normalizacion lee `2. Normalizacion\data\raw` y escribe en
`2. Normalizacion\resultados`. El benchmark lee sus consultas y juicios desde
`3. Benchmark\data` y guarda sus salidas en `3. Benchmark\resultados`.
La entrada activa contiene 6,637 noticias, diez categorías y 47 fuentes.
`2. Normalizacion/data/raw/news_raw_corpus.tsv` es una copia del corpus
`1. Scrapper/news_raw_corpus.tsv`; sus IDs y textos originales coinciden.
La normalización conserva las 6,637 filas y el benchmark compara 18
configuraciones: título/descripción, unigramas/bigramas/ambos y
frecuencia/binaria/TF-IDF. Las 71 descripciones vacías se conservan.

Las salidas anteriores se eliminaron antes de la corrida del 8 de diciembre
de 2026. `3. Benchmark/resultados/comparison.tsv` contiene la comparación
actual; `rankings.tsv` y `evaluation_results.tsv` de raíz corresponden a la
configuración con mayor nDCG@10, con P@10 como primer desempate.
`REPORT_STAGE_1.md` e `informe_resultados.pdf` se generan desde estas tablas.
No hay una carpeta de evidencia histórica mezclada con la ejecución activa.

Los juicios del benchmark son asistidos por IA y deben revisarse antes de la
entrega.
