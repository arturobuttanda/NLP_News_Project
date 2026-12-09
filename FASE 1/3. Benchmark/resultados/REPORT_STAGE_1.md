# Recuperación de noticias - Fase I

Hernandez Espinoza Ricardo; Espinoza Diaz Diana Karen; Robles Lozano Byron; Saenz Buttanda Hector Arturo; Zurita Salinas Diamanda Abigail

Informe generado desde las salidas activas: 2026-12-08T18:46:35-06:00

## Corpus y procesamiento

6,637 noticias, 47 fuentes y 10 categorías. Se reutilizó el corpus existente de 6,637 noticias, sin ejecutar otra recolección. Los IDs y metadatos se conservan; 71 descripciones originales están vacías y permanecen como tales.

| category | documents |
| --- | --- |
| ciencia | 1058 |
| deportes | 744 |
| cultura_espectaculos | 737 |
| politica | 708 |
| economia | 653 |
| tecnologia_ia | 600 |
| mundo_conflictos | 590 |
| sociedad | 539 |
| medio_ambiente | 516 |
| salud | 492 |

El pipeline normaliza título y descripción con spaCy en_core_web_sm: limpieza de caracteres y fragmentos de navegación, filtrado de palabras funcionales por POS y lematización en minúsculas. La consulta usa las mismas reglas. Se vectorizan title y description por separado, con unigramas, bigramas o ambos y representaciones de frecuencia, binaria y TF-IDF. La recuperación ordena por coseno; los empates conservan el orden del corpus.

## Benchmark y limitaciones

Se conservaron 15 consultas (cinco por nivel) y 180 juicios sobre 60 documentos. Hay cinco temas con tres formulaciones; las consultas por tema comparten juicios y no son independientes. Los documentos no juzgados reciben relevancia cero por convención del evaluador: ampliar el corpus no amplía automáticamente los juicios. La tabla de candidatos no modifica qrels.

## Comparación de configuraciones

Se ejecutaron 18 configuraciones: dos campos por tres tipos de n-gramas por tres representaciones. Cada una evalúa quince consultas con diez resultados. La selección descriptiva usa nDCG@10, después P@10 y un desempate por nombre; no existe aquí un conjunto independiente para validar esa elección.

| content | feature | representation | P@10 | R@10 | F1@10 | RR | nDCG@10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| description | unigram | tfidf | 0.0933 | 0.0778 | 0.0848 | 0.3078 | 0.1080 |
| description | both | tfidf | 0.0867 | 0.0722 | 0.0788 | 0.2725 | 0.0993 |
| description | both | frequency | 0.0667 | 0.0556 | 0.0606 | 0.3284 | 0.0951 |
| description | unigram | frequency | 0.0800 | 0.0667 | 0.0727 | 0.2522 | 0.0877 |
| description | unigram | binary | 0.0733 | 0.0611 | 0.0667 | 0.1965 | 0.0691 |
| description | both | binary | 0.0600 | 0.0500 | 0.0545 | 0.1903 | 0.0603 |
| title | unigram | binary | 0.0533 | 0.0444 | 0.0485 | 0.1519 | 0.0548 |
| title | unigram | tfidf | 0.0533 | 0.0444 | 0.0485 | 0.1389 | 0.0509 |
| title | unigram | frequency | 0.0467 | 0.0389 | 0.0424 | 0.1422 | 0.0495 |
| description | bigram | frequency | 0.0400 | 0.0333 | 0.0364 | 0.1467 | 0.0492 |
| title | both | tfidf | 0.0467 | 0.0389 | 0.0424 | 0.1679 | 0.0488 |
| description | bigram | tfidf | 0.0400 | 0.0333 | 0.0364 | 0.1467 | 0.0486 |
| title | both | frequency | 0.0400 | 0.0333 | 0.0364 | 0.1733 | 0.0462 |
| title | both | binary | 0.0400 | 0.0333 | 0.0364 | 0.1750 | 0.0461 |
| description | bigram | binary | 0.0333 | 0.0278 | 0.0303 | 0.1133 | 0.0391 |
| title | bigram | binary | 0.0333 | 0.0278 | 0.0303 | 0.1417 | 0.0368 |
| title | bigram | frequency | 0.0333 | 0.0278 | 0.0303 | 0.1417 | 0.0368 |
| title | bigram | tfidf | 0.0333 | 0.0278 | 0.0303 | 0.1417 | 0.0368 |

Mejor configuración de esta corrida: description / unigram / tfidf

P@10 = relevantes recuperados / 10; R@10 = recuperados / relevantes juzgados; F1@10 es su media armónica. RR = inverso de la posición del primer relevante en Top-10 y su media es MRR. nDCG@10 usa ganancias 2^relevancia - 1 y descuento log2(rank+1), normalizadas por el orden ideal. relevance > 0 cuenta como relevante.

## Métricas del mejor resultado

| query_id | P@10 | R@10 | F1@10 | RR | nDCG@10 |
| --- | --- | --- | --- | --- | --- |
| Q01 | 0.2000 | 0.1667 | 0.1818 | 0.5000 | 0.1788 |
| Q02 | 0.1000 | 0.0833 | 0.0909 | 0.5000 | 0.1389 |
| Q03 | 0.1000 | 0.0833 | 0.0909 | 1.0000 | 0.2201 |
| Q04 | 0.1000 | 0.0833 | 0.0909 | 0.5000 | 0.1389 |
| Q05 | 0.1000 | 0.0833 | 0.0909 | 0.2000 | 0.0932 |
| Q06 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Q07 | 0.2000 | 0.1667 | 0.1818 | 0.5000 | 0.2122 |
| Q08 | 0.4000 | 0.3333 | 0.3636 | 1.0000 | 0.4577 |
| Q09 | 0.1000 | 0.0833 | 0.0909 | 0.2500 | 0.0948 |
| Q10 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Q11 | 0.1000 | 0.0833 | 0.0909 | 0.1667 | 0.0858 |
| Q12 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Q13 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Q14 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |
| Q15 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 |

| query_id | P@10 | R@10 | F1@10 | RR | nDCG@10 |
| --- | --- | --- | --- | --- | --- |
| MEAN | 0.0933 | 0.0778 | 0.0848 | 0.3078 | 0.1080 |

### Promedios por dificultad

| difficulty_level | P@10 | R@10 | F1@10 | RR | nDCG@10 |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.1200 | 0.1000 | 0.1091 | 0.5400 | 0.1540 |
| 2 | 0.1400 | 0.1167 | 0.1273 | 0.3500 | 0.1529 |
| 3 | 0.0200 | 0.0167 | 0.0182 | 0.0333 | 0.0172 |

Los promedios pertenecen al ranking con mayor nDCG de esta corrida; no se copiaron de la evaluación sobre 2,157 noticias. Los TSV conservan mayor precisión que las tablas del PDF.

## Cinco consultas con mejor desempeño relativo

### Q08 | nivel 2 | rising consumer prices and central bank responses

P@10=0.4000; R@10=0.3333; nDCG@10=0.4577. Consulta normalizada: rise consumer price central bank response.

Primer resultado: N0340, The latest inflation data is expected to show price increases are accelerating. Relevancia juzgada: 2; aciertos juzgados: 4 de 10. Términos compartidos con el primer resultado: consumer, price, rise.

Relevante fuera del Top-10: N0239, US inflation rises more than expected - here's what is happening with prices. La coincidencia léxica ponderada y la longitud compiten con otros artículos; esta evidencia no demuestra por sí sola la causa del error.

### Q03 | nivel 1 | inflation and interest rates

P@10=0.1000; R@10=0.0833; nDCG@10=0.2201. Consulta normalizada: inflation interest rate.

Primer resultado: N0344, India’s retail inflation jumps to 5.54% in September, above estimates. Relevancia juzgada: 2; aciertos juzgados: 1 de 10. Términos compartidos con el primer resultado: inflation, interest, rate.

Relevante fuera del Top-10: N0239, US inflation rises more than expected - here's what is happening with prices. La coincidencia léxica ponderada y la longitud compiten con otros artículos; esta evidencia no demuestra por sí sola la causa del error.

### Q07 | nivel 2 | astronaut voyages and observations of distant worlds

P@10=0.2000; R@10=0.1667; nDCG@10=0.2122. Consulta normalizada: astronaut voyage observation distant world.

Primer resultado: N3063, Have astronomers spotted Planet Nine?. Relevancia juzgada: 0; aciertos juzgados: 2 de 10. Términos compartidos con el primer resultado: distant, observation.

Relevante fuera del Top-10: N0741, NASA’s Roman Space Telescope exceeds expectations by nearly 30%. La coincidencia léxica ponderada y la longitud compiten con otros artículos; esta evidencia no demuestra por sí sola la causa del error.

### Q01 | nivel 1 | cancer research and treatment

P@10=0.2000; R@10=0.1667; nDCG@10=0.1788. Consulta normalizada: cancer research treatment.

Primer resultado: N3259, 'Cancer treatment plummeted me into menopause'. Relevancia juzgada: 0; aciertos juzgados: 2 de 10. Términos compartidos con el primer resultado: cancer, treatment.

Relevante fuera del Top-10: N0307, Merck CEO tells CNBC he expects breakthrough cancer vaccine will become faster to make. La coincidencia léxica ponderada y la longitud compiten con otros artículos; esta evidencia no demuestra por sí sola la causa del error.

### Q02 | nivel 1 | NASA space missions and telescopes

P@10=0.1000; R@10=0.0833; nDCG@10=0.1389. Consulta normalizada: nasa space mission telescope.

Primer resultado: N3147, Swift has fallen: NASA's 22-year-old space telescope burns up over Sumatra. Relevancia juzgada: 0; aciertos juzgados: 1 de 10. Términos compartidos con el primer resultado: nasa, space, telescope.

Relevante fuera del Top-10: N0511, Artemis III Scientist Shares What to Expect From NASA’s Next Lunar Mission. La coincidencia léxica ponderada y la longitud compiten con otros artículos; esta evidencia no demuestra por sí sola la causa del error.

## Cinco consultas con peor desempeño relativo

### Q10 | nivel 2 | warming world threatens ecosystems and livelihoods

P@10=0.0000; R@10=0.0000; nDCG@10=0.0000. Consulta normalizada: warm world threaten ecosystem livelihood.

Primer resultado: N3515, State of the climate: 2026 likely to tie with 2024 as the warmest year on record. Relevancia juzgada: 0; aciertos juzgados: 0 de 10. Términos compartidos con el primer resultado: warm.

Relevante fuera del Top-10: N0067, US voters want more action on global heating. Why are Democrats and Republicans staying silent?. La coincidencia léxica ponderada y la longitud compiten con otros artículos; esta evidencia no demuestra por sí sola la causa del error.

### Q12 | nivel 3 | humanity exploring beyond our home planet

P@10=0.0000; R@10=0.0000; nDCG@10=0.0000. Consulta normalizada: humanity explore home planet.

Primer resultado: N3188, Scientists simulate an Earth without life to help hunt for aliens and inhabited worlds. Relevancia juzgada: 0; aciertos juzgados: 0 de 10. Términos compartidos con el primer resultado: planet.

Relevante fuera del Top-10: N0511, Artemis III Scientist Shares What to Expect From NASA’s Next Lunar Mission. La coincidencia léxica ponderada y la longitud compiten con otros artículos; esta evidencia no demuestra por sí sola la causa del error.

### Q13 | nivel 3 | why household purchasing power keeps shrinking

P@10=0.0000; R@10=0.0000; nDCG@10=0.0000. Consulta normalizada: household purchasing power keep shrink.

Primer resultado: N0387, Surprise GDP growth as UK economy stronger than first thought. Relevancia juzgada: 0; aciertos juzgados: 0 de 10. Términos compartidos con el primer resultado: shrink.

Relevante fuera del Top-10: N0239, US inflation rises more than expected - here's what is happening with prices. La coincidencia léxica ponderada y la longitud compiten con otros artículos; esta evidencia no demuestra por sí sola la causa del error.

### Q14 | nivel 3 | foreign backing for a country resisting its invading neighbor

P@10=0.0000; R@10=0.0000; nDCG@10=0.0000. Consulta normalizada: foreign backing country resist invade neighbor.

Primer resultado: N4766, Commerce Department moves to curb remote access to AI chips. Relevancia juzgada: 0; aciertos juzgados: 0 de 10. Términos compartidos con el primer resultado: country, foreign.

Relevante fuera del Top-10: N0038, Why Zelensky's meeting with Burnham matters. La coincidencia léxica ponderada y la longitud compiten con otros artículos; esta evidencia no demuestra por sí sola la causa del error.

### Q15 | nivel 3 | a hotter planet endangering living things and human prosperity

P@10=0.0000; R@10=0.0000; nDCG@10=0.0000. Consulta normalizada: hotter planet endangering live thing human prosperity.

Primer resultado: N2558, UK inflation jumps to 3.5% — cementing rate hike expectations. Relevancia juzgada: 0; aciertos juzgados: 0 de 10. Términos compartidos con el primer resultado: hotter.

Relevante fuera del Top-10: N0067, US voters want more action on global heating. Why are Democrats and Republicans staying silent?. La coincidencia léxica ponderada y la longitud compiten con otros artículos; esta evidencia no demuestra por sí sola la causa del error.

## Archivos generados

comparison.tsv compara las 18 configuraciones; rankings.tsv y evaluation_results.tsv de raíz corresponden a la mejor. Cada configuración conserva rankings, métricas por consulta, resumen global, resumen por dificultad, consultas normalizadas y resultados con texto y URL. models contiene los vectorizadores y matrices regenerados. category_distribution.tsv y source_distribution.tsv describen el corpus. Este informe está disponible en PDF y REPORT_STAGE_1.md. Los programas, consultas y juicios originales se conservan; las salidas de corridas anteriores se eliminaron.
