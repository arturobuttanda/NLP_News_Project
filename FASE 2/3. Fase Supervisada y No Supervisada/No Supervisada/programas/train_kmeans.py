"""K-Means reproducible: siete variantes, tres representaciones y siete n-gramas.

Compara representaciones, selecciona k por codo train, valida en dev y publica
el modelo final. La normalización y los transformadores residen en filtro_tematico.
No modifica el corpus ni la normalización compartida del preprocesamiento.
"""

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import itertools
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import time
import psutil
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import load_npz, save_npz
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer, normalize
from threadpoolctl import threadpool_limits
from filtro_tematico import VARIANTES, ORDENES_NGRAMAS, DOI, EDITORIAL, ENCABEZADO, NormalizacionEspecifica, NgramasSeleccionados, KMeansDocumentosValidos, filas_validas, identidad, limpiar_editorial
from filtro_tematico import filtrar_rasgos, VARIANTES_FILTRADAS


# RUTAS: parents[1] identifica la tarea; parents[3] identifica FASE 2, donde está el preprocesamiento.
TASK_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = Path(__file__).resolve().parents[3]
PREPROCESSING_RESULTS_DIR = ROOT_DIR / "2. Preprocesamiento (Scrapper, Normalizacion, Vectorial)" / "resultados"
RESULTADOS_DIR = TASK_DIR / "resultados"
REPRESENTACIONES = ("binary", "frecuencia", "tfidf")
# Misma semilla en KMeans y TruncatedSVD para reproducibilidad dentro del mismo entorno.
SEMILLA = 0


# FUNCIÓN: digest
# Genera una huella SHA-256 de datos serializables; permite identificar configuraciones y detectar cambios.
def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


# FUNCIÓN: comprobar_memoria
# Comprueba la RAM disponible antes de operaciones costosas; interrumpe conservando el avance si falta memoria.
def comprobar_memoria(args):
    """Control recuperable: no cambia la rejilla ni descarta configuraciones."""
    if psutil.virtual_memory().available < args.min_available_mb * 1024**2:
        raise MemoryError("Memoria disponible insuficiente; checkpoint conservado para reanudar.")


# FUNCIÓN: guardar_atomico
# Recibe una ruta y contenido; escribe primero un temporal y después sustituye el destino para evitar archivos incompletos.
def guardar_atomico(path, contenido):
    """Cierra el temporal antes de sustituir el archivo, también en Windows."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporal = tempfile.mkstemp(prefix="." + path.name, dir=path.parent)
    os.close(fd)
    try:
        if isinstance(contenido, pd.DataFrame):
            contenido.to_csv(temporal, sep="\t", index=False)
        elif isinstance(contenido, str):
            Path(temporal).write_text(contenido, encoding="utf-8")
        else:
            Path(temporal).write_text(json.dumps(contenido, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        os.replace(temporal, path)
    finally:
        if os.path.exists(temporal):
            os.unlink(temporal)


# FUNCIÓN: cargar_datos
# Lee el TSV del corpus y valida identificadores, texto y particiones; devuelve los documentos y su ruta sin crear otro reparto.
def cargar_datos(ruta=None):
    """El mismo corpus preparado; orden y particiones se verifican, no se rehacen."""
    path = Path(ruta) if ruta else PREPROCESSING_RESULTS_DIR / "1. Combinado" / "1. Ind Tokenizado" / "N-gramas" / "labeled_documents.tsv"
    # El archivo conserva document_id, texto, categoría y split.
    # "split" dice a qué partición pertenece cada noticia: train, dev o test.
    # sep="\t" porque es un TSV; dtype=str lee todo como texto y conserva los identificadores.
    df = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    required = {"document_id", "text", "category", "split"}
    if not required.issubset(df.columns):
        raise ValueError(f"Faltan columnas del corpus: {required - set(df.columns)}")
    if df.empty or not df.document_id.is_unique or df.document_id.str.strip().eq("").any():
        raise ValueError("El corpus requiere IDs únicos, no vacíos, y al menos un documento.")
    if set(df.split) != {"train", "dev", "test"}:
        raise ValueError("Se requieren exactamente las particiones train/dev/test existentes.")
    return df, path


# FUNCIÓN: preparar_tokens
# Recibe documentos y huellas de procedencia; genera o recupera los tokens de las siete variantes sin cambiar las particiones.
def preparar_tokens(df, cache, corpus_hash, normalizador_hash):
    """Transformaciones fijas: se cachean sin aprender de dev ni test."""
    path = cache / (digest([corpus_hash, normalizador_hash]) + "_tokens.joblib")
    if path.exists():
        return joblib.load(path)
    resultado = {}
    for modo in VARIANTES:
        print(f"Preparando normalización específica: {modo}", flush=True)
        resultado[modo] = NormalizacionEspecifica(modo).fit_transform(df.text.tolist())
    cache.mkdir(parents=True, exist_ok=True)
    joblib.dump(resultado, path)
    return resultado


# FUNCIÓN: residual_editorial
# Detecta marcadores DOI o editoriales que persisten en los tokens; devuelve un indicador de ruido para los controles de selección.
def residual_editorial(tokens):
    """Indicadores concretos, no una lista genérica que borre nombres o números."""
    pares = set(zip(tokens, tokens[1:]))
    return "doi" in tokens or bool(pares & {("publish", "online"), ("published", "online"), ("continue", "reading"), ("continue", "read")})


# FUNCIÓN: construir_matriz
# Recibe tokens, máscaras, representación y n-gramas; aprende vocabulario solo con train y devuelve matrices train/dev, vectorizador y carpeta.
def construir_matriz(tokens, masks, rep, ngram, cache, key, args, modo=None):
    """Vocabulario y DF solo de train. Matrices privadas L2 para agrupamiento."""
    folder = cache / key
    if (folder / "completa.json").exists():
        return (load_npz(folder / "train.npz"), load_npz(folder / "dev.npz"),
                joblib.load(folder / "vectorizador.joblib"), folder)
    ocurrencias = NgramasSeleccionados(ORDENES_NGRAMAS[ngram]).transform(tokens)
    opciones = dict(analyzer=filtrar_rasgos if modo in VARIANTES_FILTRADAS else identidad,
                    min_df=args.min_df, max_df=args.max_df, max_features=args.max_features or None)
    vectorizador = (TfidfVectorizer(sublinear_tf=True, **opciones) if rep == "tfidf"
                    else CountVectorizer(binary=rep == "binary", **opciones))
    train = [ocurrencias[i] for i in np.flatnonzero(masks["train"])]
    dev = [ocurrencias[i] for i in np.flatnonzero(masks["dev"])]
    X = normalize(vectorizador.fit_transform(train).astype(np.float64)).tocsr()
    D = normalize(vectorizador.transform(dev).astype(np.float64)).tocsr()
    folder.mkdir(parents=True, exist_ok=True)
    save_npz(folder / "train.npz", X)
    save_npz(folder / "dev.npz", D)
    joblib.dump(vectorizador, folder / "vectorizador.joblib")
    guardar_atomico(folder / "completa.json", {"key": key, "columnas": X.shape[1], "ajuste": "train", "filtro_periodistico":modo in VARIANTES_FILTRADAS})
    return X, D, vectorizador, folder


# FUNCIÓN: proyectar
# Recibe matrices train/dev y dimensión; ajusta SVD solo con train, transforma dev y devuelve ambos espacios y el proyector.
def proyectar(X, D, dimension, folder):
    if not dimension:
        return X, D, None
    marker = folder / f"svd{dimension}.json"
    if marker.exists():
        return np.load(folder / f"svd{dimension}_train.npy"), np.load(folder / f"svd{dimension}_dev.npy"), joblib.load(folder / f"svd{dimension}.joblib")
    if dimension >= min(X.shape):
        raise ValueError(f"SVD={dimension} incompatible con la forma {X.shape}.")
    svd = TruncatedSVD(n_components=dimension, random_state=SEMILLA)
    # DÓNDE APLICA SVD: fit_transform aprende la proyección en TRAIN; DEV recibe solo transform.
    # La normalización L2 posterior mantiene comparables las magnitudes en el espacio reducido.
    A = normalize(svd.fit_transform(X))
    B = normalize(svd.transform(D))
    np.save(folder / f"svd{dimension}_train.npy", A)
    np.save(folder / f"svd{dimension}_dev.npy", B)
    joblib.dump(svd, folder / f"svd{dimension}.joblib")
    guardar_atomico(marker, {"dimension": dimension, "l2_antes": True, "l2_despues": True})
    return A, B, svd


# FUNCIÓN: evaluar_configuracion
# Entrena K-Means con A (train), asigna B (dev) y calcula métricas y controles; devuelve evaluación, modelo y asignaciones.
def evaluar_configuracion(A, B, k, y_dev, args):
    """No recibe categorías en fit. ARI/NMI son exclusivamente externos."""
    # DÓNDE AJUSTA K-MEANS: A contiene solo TRAIN; no se pasan etiquetas al fit.
    # predict asigna dev al centroide aprendido más cercano y no reentrena nada.
    modelo = KMeansDocumentosValidos(k, SEMILLA, args.n_init, args.max_iter).fit(A)
    tr, dv = modelo.predict(A), modelo.predict(B)
    good_tr, good_dv = tr >= 0, dv >= 0
    sizes_tr = np.bincount(tr[good_tr], minlength=k)
    sizes_dv = np.bincount(dv[good_dv], minlength=k)
    nlabels = len(np.unique(dv[good_dv]))
    # Silhouette se calcula en DEV sin categorías: valores altos indican mayor separación; cerca de cero, solapamiento.
    # ARI/NMI frente a categorías son métricas externas; no eligen los centros ni la configuración.
    # El ARI de estabilidad entre semillas, usado después, compara asignaciones entre sí y no usa categorías.
    sil = float(silhouette_score(B[good_dv], dv[good_dv], metric="euclidean")) if 2 <= nlabels < good_dv.sum() else None
    minimum = max(2, math.ceil(args.min_cluster_fraction * good_tr.sum()))
    largest = float(sizes_tr.max() / good_tr.sum())
    largest_dev = float(sizes_dv.max() / good_dv.sum()) if good_dv.any() else 1.0
    razones = []
    if k < args.min_clusters: razones.append("k_inferior_al_minimo_solicitado")
    if sizes_tr.min() < minimum: razones.append("grupo_train_demasiado_pequeno")
    if (sizes_dv == 0).any(): razones.append("grupos_sin_documentos_dev")
    if largest > args.max_cluster_share or largest_dev > args.max_cluster_share: razones.append("concentracion_excesiva")
    if good_tr.mean() < args.min_coverage or good_dv.mean() < args.min_coverage: razones.append("cobertura_insuficiente")
    if sil is None: razones.append("silhouette_no_definido")
    result = dict(silhouette=sil, ari=float(adjusted_rand_score(y_dev[good_dv], dv[good_dv])) if good_dv.any() else None,
                  nmi=float(normalized_mutual_info_score(y_dev[good_dv], dv[good_dv])) if good_dv.any() else None,
                  train_sizes=json.dumps(sizes_tr.tolist()), dev_sizes=json.dumps(sizes_dv.tolist()),
                  coverage_train=float(good_tr.mean()), coverage_dev=float(good_dv.mean()),
                  largest_cluster_share=largest, largest_dev_cluster_share=largest_dev,
                  min_train_cluster_size=int(sizes_tr.min()), occupied_dev_clusters=int(nlabels),
                  eligible=not razones, rejection_reason=";".join(razones), status="evaluated")
    return result, modelo, tr, dv


# FUNCIÓN: publicar
# Copia las salidas de una corrida completa a las carpetas oficiales y actualiza su manifiesto; no ajusta modelos.
def publicar(run_dir, fingerprint):
    """Publica únicamente una corrida completa; conserva las salidas anteriores."""
    manifest_path = RESULTADOS_DIR / "run_manifest.json"
    old = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    if old.get("fingerprint") != fingerprint:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        archive = RESULTADOS_DIR / "historico" / stamp
        for name in ("01_experimentacion", "02_asignaciones", "03_interpretacion"):
            if (RESULTADOS_DIR / name).exists():
                shutil.copytree(RESULTADOS_DIR / name, archive / name)
        if manifest_path.exists():
            archive.mkdir(parents=True, exist_ok=True)
            shutil.copy2(manifest_path, archive / "run_manifest.json")
    for name in ("01_experimentacion", "02_asignaciones", "03_interpretacion"):
        for source in (run_dir / name).iterdir():
            target = RESULTADOS_DIR / name / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            temp = target.with_name("." + target.name + ".publicando")
            shutil.copy2(source, temp)
            os.replace(temp, target)
    guardar_atomico(manifest_path, json.loads((run_dir / "manifest.json").read_text(encoding="utf-8")))


# FUNCIÓN: exportar_ganador
# Reconstruye el candidato inicial con train, aplica sus transformaciones a test y exporta asignaciones, métricas, representantes y modelo.
def exportar_ganador(df, tokens, masks, record, run_dir, cache, args, y_dev):
    """Congela la selección antes de transformar y medir test."""
    modo, rep, ngram, dimension, k = (record[x] for x in ("normalization", "representation_name", "ngram", "svd_components", "k"))
    X, D, vect, folder = construir_matriz(tokens[modo], masks, rep, ngram, cache, record["matrix_key"], args, modo=modo)
    A, B, svd = proyectar(X, D, dimension, folder)
    measured, modelo, tr, dv = evaluar_configuracion(A, B, k, y_dev, args)
    if not np.isclose(measured["silhouette"], record["silhouette"], atol=1e-8):
        raise RuntimeError("La reconstrucción del ganador no reproduce su evaluación de dev.")
    # PARTE 2: ASIGNAR CLÚSTERES A TRAIN / DEV / TEST.
    # Ahora se transforma test con vocabulario, SVD y centros aprendidos solo con train.
    test_tokens = [tokens[modo][i] for i in np.flatnonzero(masks["test"])]
    T = normalize(vect.transform(NgramasSeleccionados(ORDENES_NGRAMAS[ngram]).transform(test_tokens)).astype(np.float64))
    C = normalize(svd.transform(T)) if svd is not None else T
    ts = modelo.predict(C)
    steps = [("texto", NormalizacionEspecifica(modo)), ("ngramas", NgramasSeleccionados(ORDENES_NGRAMAS[ngram])),
             ("vect", vect), ("l2_pre", Normalizer())]
    if svd is not None: steps += [("svd", svd), ("l2_post", Normalizer())]
    pipeline = Pipeline(steps + [("km", modelo)])
    sample = df.loc[masks["train"], "text"].head(12).tolist()
    if not np.array_equal(pipeline.predict(sample), tr[:len(sample)]):
        raise RuntimeError("El pipeline guardado no reproduce la representación cacheada.")
    configuration = f"{modo}; {rep} {ngram}; L2; SVD={dimension}; k={k}; run={record['run_id']}"
    assignment_rows = []
    metrics = []
    for split, labels, features in (("train", tr, A), ("dev", dv, B), ("test", ts, C)):
        part = df.loc[masks[split]]
        if len(labels) != len(part): raise RuntimeError(f"Desalineación en {split}.")
        good = labels >= 0
        for doc_id, cluster in zip(part.document_id, labels, strict=True):
            assignment_rows.append(dict(document_id=doc_id, split=split, cluster_id=int(cluster),
                **{"method/configuration": configuration}, experiment_id=record["experiment_id"],
                run_id=record["run_id"], represented=bool(cluster >= 0)))
        unique = len(np.unique(labels[good]))
        metrics.append(dict(split=split, documents=len(part), represented_documents=int(good.sum()),
            coverage=float(good.mean()), sizes=json.dumps(np.bincount(labels[good], minlength=k).tolist()),
            silhouette=float(silhouette_score(features[good], labels[good])) if 2 <= unique < good.sum() else None,
            ari=float(adjusted_rand_score(part.category.values[good], labels[good])) if good.any() else None,
            nmi=float(normalized_mutual_info_score(part.category.values[good], labels[good])) if good.any() else None,
            experiment_id=record["experiment_id"], run_id=record["run_id"]))
    out = run_dir / "02_asignaciones"
    guardar_atomico(out / "clustering_results.tsv", pd.DataFrame(assignment_rows))
    interp = run_dir / "03_interpretacion"
    guardar_atomico(interp / "clustering_metrics.tsv", pd.DataFrame(metrics))
    docs_tr = df.loc[masks["train"]].reset_index(drop=True).copy()
    docs_tr["cluster_id"] = tr
    terms = vect.get_feature_names_out()
    rows, lines = [], ["# Interpretación de clústeres", "", configuration,
        "", "Los tamaños y representantes siguientes corresponden a train.",
        "Los términos son medias en el espacio léxico L2; no nombres de categorías inferidos automáticamente.",
        "cluster_id=-1 identifica documentos sin representación, no un grupo temático.", ""]
    distances = euclidean_distances(A, modelo.cluster_centers_)
    for cluster in range(k):
        indices = np.flatnonzero(tr == cluster)
        if len(indices) < 2: raise RuntimeError("El ganador no tiene dos representantes por grupo.")
        # PARTE 3: INTERPRETACIÓN; top diez términos según la media léxica de los documentos train del grupo.
        # argsort ordena de menor a mayor; [::-1] invierte el orden y [:10] conserva los diez pesos mayores.
        lexical_mean = np.asarray(X[indices].mean(axis=0)).ravel()
        top = [str(terms[i]) for i in np.argsort(lexical_mean)[::-1][:10] if lexical_mean[i] > 0]
        # Dos documentos más cercanos al centroide en el espacio del modelo: representantes de TRAIN.
        closest = indices[np.argsort(distances[indices, cluster])[:2]]
        representatives = docs_tr.iloc[closest]
        counts = docs_tr.iloc[indices].category.value_counts()
        dominant = f"{counts.index[0]} ({100*counts.iloc[0]/len(indices):.1f}%)"
        rows.append(dict(cluster_id=cluster, size=len(indices), top_words=", ".join(top),
            representative_document_ids=", ".join(representatives.document_id), dominant_category=dominant,
            experiment_id=record["experiment_id"], run_id=record["run_id"]))
        lines += [f"## Clúster {cluster}: {len(indices)} noticias", f"Términos: {', '.join(top)}", f"Referencia externa dominante: {dominant}"]
        lines += [f"- {r.document_id}: {r.text[:180]}" for r in representatives.itertuples()]
        lines.append("")
    guardar_atomico(interp / "cluster_interpretation.tsv", pd.DataFrame(rows))
    guardar_atomico(interp / "cluster_interpretation.md", "\n".join(lines))
    # PARTE 4: TABLA DE CONTINGENCIA (clúster frente a categoría real).
    # crosstab cuenta cuántas noticias de cada categoría real cayeron en cada clúster; solo interpretación externa.
    contingency = pd.crosstab(docs_tr.cluster_id, docs_tr.category, margins=True)
    guardar_atomico(interp / "contingency_table.txt", "CLÚSTER VS CATEGORÍA DE REFERENCIA EN TRAIN (solo interpretación)\n\n" + contingency.to_string())
    joblib.dump(pipeline, interp / "pipeline_kmeans.joblib")
    guardar_atomico(interp / "selected_configuration.json", record)
    return metrics


# FUNCIÓN: ejecutar_agrupamiento
# Coordina datos, representaciones, 1470 pruebas, recuperación y elección inicial por dev; devuelve la carpeta de la corrida.
def ejecutar_agrupamiento(args):
    df, corpus_path = cargar_datos(args.corpus)
    # PARTICIONES: estas máscaras seleccionan el split existente; aquí no se crea otro reparto 70/15/15.
    masks = {s: (df.split == s).values for s in ("train", "dev", "test")}
    y_dev = df.loc[masks["dev"], "category"].values
    files = [Path(__file__), Path(__file__).with_name("filtro_tematico.py")]
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    versions = {p: version(p) for p in ("numpy", "scipy", "scikit-learn", "pandas", "spacy", "en_core_web_sm", "joblib", "threadpoolctl", "psutil")}
    corpus_hash = digest(df.to_dict(orient="records"))
    settings = {k: v for k, v in vars(args).items() if k not in {"corpus", "no_publish", "threads", "min_available_mb"}}
    fingerprint = digest(dict(settings=settings, code=hashes, corpus=corpus_hash, versions=versions))
    published = RESULTADOS_DIR / "run_manifest.json"
    if published.exists():
        current = json.loads(published.read_text(encoding="utf-8"))
        if current.get("estado") == "complete" and current.get("codigo") == hashes and current.get("versiones") == versions and current.get("corpus_sha256") == corpus_hash and current.get("configuracion") == settings:
            print("Corrida compatible completa; se conservan el modelo final y sus resultados test.", flush=True)
            return RESULTADOS_DIR / "corridas" / current["run_id"]
    run_id = fingerprint[:16]
    run_dir = RESULTADOS_DIR / "corridas" / run_id
    cache = RESULTADOS_DIR / "cache_especifica"
    run_dir.mkdir(parents=True, exist_ok=True)
    full = set(args.normalizaciones)==set(VARIANTES) and set(args.representaciones)==set(REPRESENTACIONES) and set(args.ngramas)==set(ORDENES_NGRAMAS) and set(args.ks)=={4,6,8,10,12}
    previous_path = run_dir / "manifest.json"
    if previous_path.exists():
        previous = json.loads(previous_path.read_text(encoding="utf-8"))
        if previous.get("estado")=="complete" and previous.get("fingerprint")==fingerprint:
            if full and not args.no_publish: publicar(run_dir,fingerprint)
            print(f"Corrida ya completa; se reutilizan sus resultados sin volver a evaluar test: {run_dir}",flush=True)
            return run_dir
    manifest = dict(run_id=run_id, fingerprint=fingerprint, corpus=str(corpus_path.resolve()), corpus_sha256=corpus_hash,
        documentos=len(df), particiones={s:int(m.sum()) for s,m in masks.items()}, versiones=versions,
        codigo=hashes, configuracion=settings, estado="running", criterio="Silhouette de dev entre candidatos admisibles y estables; etiquetas solo externas")
    guardar_atomico(run_dir / "manifest.json", manifest)
    tokens = preparar_tokens(df, cache, corpus_hash, digest([hashes["filtro_tematico.py"], versions]))
    quality_rows = []
    for i, r in enumerate(df.itertuples()):
        clean = limpiar_editorial(r.text)
        quality_rows.append(dict(document_id=r.document_id, split=r.split, doi=bool(DOI.search(r.text)),
            editorial=bool(ENCABEZADO.search(r.text) or EDITORIAL.search(r.text)),
            caracteres_originales=len(r.text), caracteres_limpios=len(clean), cambio=(clean != r.text)))
    guardar_atomico(run_dir / "01_experimentacion" / "limpieza_editorial.tsv", pd.DataFrame(quality_rows))
    checks = {}
    for modo in args.normalizaciones:
        checks[modo] = {s:float(np.mean([residual_editorial(tokens[modo][i]) for i in np.flatnonzero(masks[s])])) for s in ("train", "dev")}
    # BARRIDO: siete preprocesamientos × tres representaciones × siete n-gramas = 147 perfiles.
    # Con dos opciones SVD (sin reducción/100) y cinco k: 147 × 2 × 5 = 1470 experimentos.
    # Cada k representa una hipótesis distinta sobre el número de grupos.
    plan = list(itertools.product(args.normalizaciones, args.representaciones, args.ngramas, (0,100), args.ks))
    expected = {digest([modo, rep, ng, dim, k]): (i, modo, rep, ng, dim, k)
                for i,(modo,rep,ng,dim,k) in enumerate(plan,1)}
    state_path = run_dir / "checkpoint.json"
    state = None
    # REANUDACIÓN ACTUAL: se recuperan checkpoints compatibles, no logs ni rangos fijos de una corrida antigua.
    backups = [state_path, run_dir / "checkpoint.prev.json"] + sorted((run_dir / "checkpoints_temporales").glob("checkpoint_*.json"), reverse=True)
    for backup in backups:
        if not backup.exists(): continue
        try: candidate = json.loads(backup.read_text(encoding="utf-8"))
        except (ValueError,OSError): continue
        if candidate.get("fingerprint")==fingerprint:
            state = candidate
            break
    if state is None: state = {"fingerprint":fingerprint,"records":[]}
    if state["fingerprint"] != fingerprint: raise ValueError("Checkpoint incompatible con esta corrida.")
    records = {r["configuration_key"]:r for r in state["records"]}
    if len(records) != len(state["records"]) or not set(records).issubset(expected):
        raise ValueError("Checkpoint con configuraciones repetidas o desconocidas.")
    matrix_plan = list(itertools.product(args.normalizaciones,args.representaciones,args.ngramas))
    # FUNCIÓN: checkpoint
    # Guarda el avance recuperable de las configuraciones y una copia cada 100 pruebas; permite reanudar sin repetir ajustes completos.
    def checkpoint():
        content = dict(fingerprint=fingerprint, records=list(records.values()))
        if state_path.exists():
            guardar_atomico(run_dir / "checkpoint.prev.json", state_path.read_text(encoding="utf-8"))
        guardar_atomico(state_path, content)
        if records and len(records)%100==0:
            target = run_dir / "checkpoints_temporales" / f"checkpoint_{len(records):04d}.json"
            if not target.exists(): guardar_atomico(target, content)
    checkpoint()
    started = time.time()
    for matrix_no,(modo,rep,ng) in enumerate(matrix_plan,1):
        pending = [(key,item) for key,item in expected.items() if item[1:4]==(modo,rep,ng) and key not in records]
        if not pending: continue
        matrix_key = digest([corpus_hash,hashes,versions,modo,rep,ng,args.min_df,args.max_df,args.max_features])
        print(f"Matriz {matrix_no}/{len(matrix_plan)}: {modo} | {rep} {ng}; pendientes={len(pending)}",flush=True)
        error = None
        comprobar_memoria(args)
        try:
            X,D,_,folder = construir_matriz(tokens[modo],masks,rep,ng,cache,matrix_key,args,modo=modo)
            coverage = {"train":float(filas_validas(X).mean()),"dev":float(filas_validas(D).mean())}
        except ValueError as exc:
            error = str(exc);coverage = {"train":0.,"dev":0.}
        for dimension in (0,100):
            projected = None
            if not error:
                comprobar_memoria(args)
                try: projected = proyectar(X,D,dimension,folder)
                except ValueError as exc: projection_error=str(exc)
                else: projection_error=None
            for key,(i,_,_,_,dim,k) in pending:
                if dim != dimension: continue
                record = dict(experiment_id=f"U{i:04d}",task="clustering",configuration_key=key,run_id=run_id,
                    normalization=modo,representation=f"{rep} {ng}",representation_name=rep,ngram=ng,
                    method="KMeans" if not dim else f"KMeans+SVD({dim})",svd_components=dim,k=k,matrix_key=matrix_key,
                    hyperparameters=f"k={k}, init=k-means++, n_init={args.n_init}, max_iter={args.max_iter}, random_state=0, L2={'pre+post' if dim else 'pre'}, filtro_periodistico={modo in VARIANTES_FILTRADAS}",
                    configuration_role="baseline" if modo=="tokenizado_minimo" else "processed",selected="no",
                    coverage_train=coverage["train"],coverage_dev=coverage["dev"],eligible=False,silhouette=None,ari=None,nmi=None,
                    domain_feature_filter=modo in VARIANTES_FILTRADAS)
                if error:
                    record.update(status="error",rejection_reason=error)
                elif projected is None:
                    record.update(status="error",rejection_reason=projection_error)
                else:
                    comprobar_memoria(args)
                    try:
                        result,_,_,_ = evaluar_configuracion(projected[0],projected[1],k,y_dev,args)
                        record.update(result)
                    except (ValueError,FloatingPointError) as exc:
                        record.update(status="error",rejection_reason=str(exc))
                    if max(checks[modo].values()) > args.max_editorial_fraction:
                        record["eligible"] = False
                        record["rejection_reason"] = ";".join(filter(None,[record["rejection_reason"],"ruido_editorial_residual"]))
                record["editorial_fraction_train"] = checks[modo]["train"]
                record["editorial_fraction_dev"] = checks[modo]["dev"]
                records[key] = record
                checkpoint()
        checkpoint()
        print(f"Registradas {len(records)}/{len(expected)}; admisibles={sum(r['eligible'] for r in records.values())}; segundos={time.time()-started:.1f}",flush=True)
    if set(records) != set(expected): raise RuntimeError("El barrido tiene configuraciones faltantes.")
    # SELECCIÓN POR DEV: ordena candidatos admisibles por Silhouette antes de comprobar su estabilidad entre semillas.
    eligible = sorted([r for r in records.values() if r["eligible"]],key=lambda r:(-r["silhouette"],r["configuration_key"]))
    winner = None
    for record in (eligible if args.stability_candidates==0 else eligible[:args.stability_candidates]):
        X,D,_,folder = construir_matriz(tokens[record["normalization"]],masks,record["representation_name"],record["ngram"],cache,record["matrix_key"],args,modo=record["normalization"])
        A,B,_ = proyectar(X,D,record["svd_components"],folder)
        reference = KMeansDocumentosValidos(record["k"],SEMILLA,args.n_init,args.max_iter).fit(A).predict(B)
        good = reference >= 0
        scores = []
        for seed in (1,2):
            other = KMeansDocumentosValidos(record["k"],seed,args.n_init,args.max_iter).fit(A).predict(B)
            scores.append(float(adjusted_rand_score(reference[good],other[good])))
        record["stability_ari"] = float(np.mean(scores))
        record["stability_seeds"] = "0,1,2"
        print(f"Estabilidad {record['experiment_id']}: {record['stability_ari']:.4f}",flush=True)
        if record["stability_ari"] >= args.min_stability:
            winner = record
            break
        record["rejection_reason"] = "estabilidad_insuficiente"
        record["eligible"] = False
    checkpoint()
    if winner is None:
        guardar_atomico(run_dir / "01_experimentacion" / "clustering_experiments.tsv",pd.DataFrame(records.values()))
        manifest["estado"]="sin_ganador_admisible"
        guardar_atomico(run_dir / "manifest.json",manifest)
        raise RuntimeError(f"Ningún finalista supera los controles. Diagnóstico: {run_dir}. No se publica un falso ganador.")
    # SELECCIÓN INICIAL: se marca el candidato admisible y estable elegido por Silhouette dev.
    # La elección final de k mediante el codo se realiza después en adoptar_codo.
    winner["selected"] = "yes"
    ordered = sorted(records.values(),key=lambda r:int(r["experiment_id"][1:]))
    table = pd.DataFrame(ordered)
    if table.configuration_key.duplicated().any() or table.selected.eq("yes").sum()!=1:
        raise RuntimeError("Registro inconsistente: duplicados o selección no única.")
    guardar_atomico(run_dir / "01_experimentacion" / "clustering_experiments.tsv",table)
    baseline = [r for r in ordered if r["configuration_role"]=="baseline" and r["silhouette"] is not None]
    if baseline:
        ref = max(baseline,key=lambda r:r["silhouette"])
        guardar_atomico(run_dir / "01_experimentacion" / "baseline_comparison.tsv",pd.DataFrame([dict(
            baseline_experiment_id=ref["experiment_id"],baseline_silhouette=ref["silhouette"],baseline_eligible=ref["eligible"],
            champion_experiment_id=winner["experiment_id"],champion_silhouette=winner["silhouette"],
            silhouette_delta=winner["silhouette"]-ref["silhouette"],note="Configuraciones completas; la diferencia no aísla un único factor.")]))
    metrics = exportar_ganador(df,tokens,masks,winner,run_dir,cache,args,y_dev)
    manifest.update(estado="complete",configuraciones_previstas=len(expected),configuraciones_registradas=len(records),
        evaluadas=sum(r["status"]=="evaluated" for r in records.values()),ganador=winner,metricas=metrics)
    guardar_atomico(run_dir / "manifest.json",manifest)
    full = set(args.normalizaciones)==set(VARIANTES) and set(args.representaciones)==set(REPRESENTACIONES) and set(args.ngramas)==set(ORDENES_NGRAMAS) and set(args.ks)=={4,6,8,10,12}
    if full and not args.no_publish:
        publicar(run_dir,fingerprint)
    print(json.dumps(dict(corrida=str(run_dir.resolve()),publicada=full and not args.no_publish,ganador=winner,metricas=metrics),ensure_ascii=False,indent=2),flush=True)
    return run_dir


# FUNCIÓN: build_parser
# Define argumentos de terminal, valores predeterminados y opciones permitidas; devuelve el analizador sin entrenar.
def build_parser():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus",type=Path)
    parser.add_argument("--normalizaciones",nargs="+",choices=list(VARIANTES),default=list(VARIANTES))
    parser.add_argument("--representaciones",nargs="+",choices=REPRESENTACIONES,default=list(REPRESENTACIONES))
    parser.add_argument("--ngramas",nargs="+",choices=list(ORDENES_NGRAMAS),default=list(ORDENES_NGRAMAS))
    parser.add_argument("--ks",nargs="+",type=int,default=[4,6,8,10,12])
    parser.add_argument("--min-clusters",type=int,default=6)
    parser.add_argument("--min-df",type=int,default=2)
    parser.add_argument("--max-df",type=float,default=.95)
    parser.add_argument("--max-features",type=int,default=0,help="0 conserva todas las características que superan min_df/max_df")
    parser.add_argument("--n-init",type=int,default=10)
    parser.add_argument("--max-iter",type=int,default=300)
    parser.add_argument("--min-coverage",type=float,default=.95)
    parser.add_argument("--max-cluster-share",type=float,default=.50)
    parser.add_argument("--min-cluster-fraction",type=float,default=.005)
    parser.add_argument("--max-editorial-fraction",type=float,default=.01)
    parser.add_argument("--stability-candidates",type=int,default=0,help="0 no limita la cantidad de finalistas examinados")
    parser.add_argument("--min-stability",type=float,default=.30)
    parser.add_argument("--threads",type=int,default=1)
    parser.add_argument("--min-available-mb",type=int,default=700)
    parser.add_argument("--no-publish",action="store_true")
    return parser


# Selección final de k: codo de inercia train y validación dev.


# FUNCIÓN: detectar_codo
# Recibe k e inercias train; normaliza la curva y devuelve el punto más alejado de la recta de extremos y su prominencia.
def detectar_codo(ks,inercias,min_prominencia=.05):
    x=np.asarray(ks,dtype=float);y=np.asarray(inercias,dtype=float)
    if len(x)<3 or len(x)!=len(y) or not np.isfinite(y).all():
        raise ValueError("Una curva requiere al menos tres pares k/inercia finitos.")
    if np.any(np.diff(x)<=0) or np.any(y<0):raise ValueError("k debe crecer y las inercias deben ser no negativas.")
    drop=float(y[0]-y[-1])
    if drop<=max(1e-12,abs(float(y[0]))*1e-10):
        return dict(k_codo=None,prominencia=0.,definido=False,motivo="curva_sin_descenso",distancias=[0.]*len(x),inercia_normalizada=[0.]*len(x))
    xn=(x-x[0])/(x[-1]-x[0]);yn=(y-y[-1])/drop
    # CODO GEOMÉTRICO: compara la curva normalizada con la recta entre extremos; no compara inercias de representaciones diferentes.
    distances=1-xn-yn
    index=int(np.argmax(distances[1:-1]))+1
    strength=float(distances[index])
    defined=strength>=min_prominencia
    return dict(k_codo=int(x[index]),prominencia=strength,definido=bool(defined),
        motivo="" if defined else "codo_debil_o_curva_casi_lineal",distancias=distances.tolist(),inercia_normalizada=yn.tolist(),
        incrementos_inercia=int(np.sum(np.diff(y)>max(1e-10,abs(float(y[0]))*1e-8))),
        cerca_limite=bool(index==len(x)-2))


# FUNCIÓN: graficar_codo
# Recibe la curva, el codo y la ruta de salida; guarda gráficos de inercia y separación respecto a la recta en PNG/SVG.
def graficar_codo(points,result,path,title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ks=[r["k"] for r in points];values=[r["inertia_train"] for r in points]
    fig,axes=plt.subplots(1,2,figsize=(11,4.3))
    axes[0].plot(ks,values,"o-",color="#2456a6",markersize=3)
    axes[0].set(xlabel="k usado para construir la curva",ylabel="Inercia train (WCSS)",title="Curva de inercia")
    if result["k_codo"] is not None:
        axes[0].axvline(result["k_codo"],color="#a33b35",linestyle="--",label=f"Codo: k={result['k_codo']}")
        axes[0].legend()
    axes[1].plot(ks,result["distancias"],"o-",color="#087e79",markersize=3)
    axes[1].set(xlabel="k",ylabel="Distancia normalizada a la recta",title=f"Prominencia: {result['prominencia']:.4f}")
    for ax in axes:ax.grid(alpha=.2)
    fig.suptitle(title,fontsize=10);fig.tight_layout()
    fig.savefig(path,dpi=140)
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)


os.environ.setdefault("LOKY_MAX_CPU_COUNT","1")


BASE=RESULTADOS_DIR


# FUNCIÓN: preparar_espacios
# Recibe corpus y pipeline ajustado; transforma exclusivamente train y dev y devuelve ambos espacios, dejando test fuera.
def preparar_espacios(df,pipeline):
    """El test se excluye de ambas llamadas a las transformaciones ajustadas."""
    train=df.loc[df.split.eq("train")]
    dev=df.loc[df.split.eq("dev")]
    return pipeline[:-1].transform(train.text.tolist()),pipeline[:-1].transform(dev.text.tolist())


# FUNCIÓN: calcular
# Mantiene fija la representación y entrena un K-Means por cada k; devuelve inercia train, Silhouette dev, tamaños y admisibilidad.
def calcular(df,pipeline,ks,settings):
    A,B=preparar_espacios(df,pipeline)
    rows=[]
    for k in ks:
        started=time.monotonic()
        model=KMeansDocumentosValidos(k,0,settings["n_init"],settings["max_iter"]).fit(A)
        tr=model.predict(A);dv=model.predict(B)
        valid_tr=tr>=0;valid_dv=dv>=0
        counts=np.bincount(tr[valid_tr],minlength=k);dev_counts=np.bincount(dv[valid_dv],minlength=k)
        occupied=len(np.unique(dv[valid_dv]))
        silhouette=float(silhouette_score(B[valid_dv],dv[valid_dv],metric="euclidean")) if 2<=occupied<valid_dv.sum() else None
        minimum=max(2,math.ceil(settings["min_cluster_fraction"]*valid_tr.sum()))
        reasons=[]
        if k<settings["min_clusters"]:reasons.append("menor_que_minimo_de_la_corrida_original")
        if counts.min()<minimum:reasons.append("grupo_train_demasiado_pequeno")
        if (dev_counts==0).any():reasons.append("grupos_vacios_en_dev")
        if counts.max()/valid_tr.sum()>settings["max_cluster_share"] or dev_counts.max()/valid_dv.sum()>settings["max_cluster_share"]:reasons.append("concentracion_excesiva")
        if valid_tr.mean()<settings["min_coverage"] or valid_dv.mean()<settings["min_coverage"]:reasons.append("cobertura_insuficiente")
        rows.append(dict(k=int(k),inertia_train=float(model.estimador_.inertia_),inertia_per_document=float(model.estimador_.inertia_/valid_tr.sum()),
            silhouette_dev=silhouette,train_documents=len(tr),dev_documents=len(dv),represented_train=int(valid_tr.sum()),represented_dev=int(valid_dv.sum()),
            train_sizes=json.dumps(counts.tolist()),dev_sizes=json.dumps(dev_counts.tolist()),
            largest_train_share=float(counts.max()/valid_tr.sum()),largest_dev_share=float(dev_counts.max()/valid_dv.sum()),
            min_train_size=int(counts.min()),iterations=int(model.estimador_.n_iter_),eligible=not reasons,rejection_reason=";".join(reasons),fit_seconds=time.monotonic()-started))
        print(f"k={k:2d}; inercia train={rows[-1]['inertia_train']:.6f}; Silhouette dev={silhouette}; admisible={not reasons}",flush=True)
    return pd.DataFrame(rows)


# FUNCIÓN: ejecutar_analisis_k
# Verifica procedencia, compara k=2..20 y exporta curvas y resumen; diagnostica el modelo vigente sin modificar su ajuste ni usar test.
def ejecutar_analisis_k(resultados=BASE,k_min=2,k_max=20):
    started=time.monotonic();resultados=Path(resultados).resolve()
    manifest=json.loads((resultados/"run_manifest.json").read_text(encoding="utf-8"))
    for name,signature in manifest["codigo"].items():
        if hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()!=signature:raise ValueError("El código de las transformaciones no coincide con el modelo guardado: "+name)
    df,_=cargar_datos(manifest["corpus"])
    if digest(df.to_dict(orient="records"))!=manifest["corpus_sha256"]:raise ValueError("El corpus no coincide con el modelo.")
    cfg=manifest["ganador"]
    model_path=resultados/"03_interpretacion"/"pipeline_kmeans.joblib"
    pipeline=joblib.load(model_path)
    table=calcular(df,pipeline,list(range(k_min,k_max+1)),manifest["configuracion"])
    original=table.loc[table.k.eq(cfg["k"])]
    if len(original)!=1 or not np.isclose(float(original.iloc[0].silhouette_dev),cfg["silhouette"],atol=1e-8):raise ValueError("No se reprodujo el Silhouette dev de la configuración final.")
    elbow=detectar_codo(table.k.tolist(),table.inertia_train.tolist())
    valid=table.loc[table.eligible & table.silhouette_dev.notna()]
    best=valid.sort_values(["silhouette_dev","k"],ascending=[False,True]).iloc[0] if not valid.empty else None
    output=resultados/"04_analisis_k";output.mkdir(exist_ok=True)
    guardar_atomico(output/"analisis_k.tsv",table)
    summary=dict(source_run_id=manifest["run_id"],source_experiment_id=cfg["experiment_id"],corpus_sha256=manifest["corpus_sha256"],
        pipeline_sha256=hashlib.sha256(model_path.read_bytes()).hexdigest(),normalization=cfg["normalization"],representation=cfg["representation"],
        svd_components=cfg["svd_components"],ks=table.k.tolist(),k_original=cfg["k"],k_codo=elbow["k_codo"],codo_definido=elbow["definido"],
        prominencia_codo=elbow["prominencia"],k_mejor_silhouette_dev=int(best.k) if best is not None else None,
        mejor_silhouette_dev=float(best.silhouette_dev) if best is not None else None,
        test_utilizado=False,modelo_sustituido=False,selection_scope="Diagnóstico condicionado a la representación ganadora; no es otro barrido global.",
        method="Máxima distancia normalizada respecto a la recta de extremos; sin suavizado.",
        code={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in ("train_kmeans.py","filtro_tematico.py")})
    graficar_codo(table.to_dict(orient="records"),elbow,output/"codo_inercia.png",f"{cfg['experiment_id']}: {cfg['normalization']} | {cfg['representation']} | SVD={cfg['svd_components']}")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9,4.8));ax.plot(table.k,table.silhouette_dev,"o-",color="#087e79")
    ax.axvline(cfg["k"],color="#2456a6",linestyle="--",label=f"Modelo guardado: k={cfg['k']}")
    if elbow["k_codo"] is not None:ax.axvline(elbow["k_codo"],color="#a33b35",linestyle=":",label=f"Codo: k={elbow['k_codo']}")
    ax.set(xlabel="k",ylabel="Silhouette dev (distancia euclídea)",title="Separación en dev para la misma representación",xticks=range(k_min,k_max+1));ax.grid(alpha=.2);ax.legend();fig.tight_layout()
    fig.savefig(output/"silhouette_dev.png",dpi=150);fig.savefig(output/"silhouette_dev.svg");plt.close(fig)
    summary["adopcion_codo"] = {key: manifest["adopcion_codo"][key] for key in ("k_final", "criterion", "test_used_for_selection", "note")} if "adopcion_codo" in manifest else None
    summary["elapsed_seconds"]=time.monotonic()-started
    guardar_atomico(output/"resumen_analisis_k.json",summary)
    text=["# Codo y Silhouette de la representación ganadora","",f"Modelo vigente: {cfg['experiment_id']}, k={cfg['k']}.",
          f"Codo geométrico: k={elbow['k_codo']}; prominencia={elbow['prominencia']:.4f}; definido={elbow['definido']}.",
          f"Mejor Silhouette dev admisible en este diagnóstico: k={summary['k_mejor_silhouette_dev']}.",
          "Se utilizaron únicamente train para inercia y dev para Silhouette. Las transformaciones se mantienen fijas y test queda fuera del diagnóstico.",
          "El codo es una heurística geométrica y puede ser débil o ambiguo. No se comparan inercias de representaciones diferentes.",
          "Este análisis no reemplaza el modelo ni sus asignaciones. Si los criterios discrepan, la discrepancia forma parte del resultado y exige revisar interpretabilidad y estabilidad antes de adoptar otro k."]
    if "adopcion_codo" in manifest:
        text.append("El modelo final ya fue adaptado a k=" + str(cfg["k"]) + " mediante train_kmeans.py. La representación procede del barrido original; el codo fija k y los controles dev verifican su admisibilidad. El análisis presente verifica el modelo vigente; no vuelve a seleccionar usando test.")
    if best is not None and int(best.k)==k_max:text.append("El mejor Silhouette se encuentra en el extremo superior del rango; no demuestra un óptimo global.")
    if "adopcion_codo" in manifest:
        previous = manifest["adopcion_codo"]["base_experiment"]
        comparison = pd.DataFrame([dict(etapa=label, experiment_id=r["experiment_id"], k=r["k"], silhouette_dev=r["silhouette"], stability_ari=r["stability_ari"], largest_train_share=r["largest_cluster_share"], largest_dev_share=r["largest_dev_cluster_share"], vigente=current) for label, r, current in (("Ganador inicial del barrido", previous, False), ("Final adoptado por codo train", cfg, True))])
        guardar_atomico(output/"comparacion_modelo_final.tsv", comparison)
        text.append("comparacion_modelo_final.tsv contrasta el ganador inicial y el final mediante dev, estabilidad y concentración. El final aumenta la estabilidad, pero reduce Silhouette y concentra el 44.08 % de train en un grupo residual; elegir k por codo no garantiza coherencia temática.")
    guardar_atomico(output/"README.md","\n\n".join(text)+"\n")
    shutil.copytree(output, resultados/"corridas"/manifest["run_id"]/"04_analisis_k", dirs_exist_ok=True)
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
    return summary


os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")


BASE = RESULTADOS_DIR


# FUNCIÓN: sha
# Recibe la ruta de un archivo y devuelve su SHA-256 para comprobar la identidad del código o del modelo guardado.
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# FUNCIÓN: adoptar_codo
# Fija k según el codo train, comprueba estabilidad en dev y publica el modelo final; reutiliza las transformaciones y ajusta solo K-Means.
def adoptar_codo(resultados=BASE):
    started = time.monotonic()
    resultados = Path(resultados).resolve()
    manifest = json.loads((resultados / "run_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("adopcion_codo", {}).get("estado") == "complete":
        if manifest["adopcion_codo"]["codigo_sha256"] != sha(Path(__file__)):
            raise ValueError("La adopción existente pertenece a otro código.")
        print("Adopción del codo ya terminada; no se vuelve a evaluar test.")
        return manifest
    run = resultados / "corridas" / manifest["run_id"]
    summary = json.loads((resultados / "04_analisis_k/resumen_analisis_k.json").read_text(encoding="utf-8"))
    curve = pd.read_csv(resultados / "04_analisis_k/analisis_k.tsv", sep="\t")
    elbow = detectar_codo(curve.k.tolist(), curve.inertia_train.tolist())
    if not elbow["definido"] or elbow["k_codo"] != summary["k_codo"]:
        raise ValueError("No hay un codo reproducible definido.")
    k = int(elbow["k_codo"])
    model_path = resultados / "03_interpretacion/pipeline_kmeans.joblib"
    if sha(model_path) != summary["pipeline_sha256"] or summary["source_run_id"] != manifest["run_id"]:
        raise ValueError("El diagnóstico no pertenece al modelo vigente.")
    for name, signature in manifest["codigo"].items():
        if sha(Path(__file__).with_name(name)) != signature:
            raise ValueError("Código incompatible: " + name)
    df, _ = cargar_datos(manifest["corpus"])
    if digest(df.to_dict(orient="records")) != manifest["corpus_sha256"]:
        raise ValueError("Corpus incompatible.")
    old = manifest["ganador"].copy()
    pipeline = joblib.load(model_path)
    masks = {s: df.split.eq(s).to_numpy() for s in ("train", "dev", "test")}
    spaces = {s: pipeline[:-1].transform(df.loc[masks[s], "text"].tolist()) for s in ("train", "dev")}
    from argparse import Namespace
    # REAJUSTE FINAL DE K-MEANS: esta llamada entrena nuevos centros para k del codo usando solo TRAIN.
    # A diferencia del supervisado final, K-Means NO concatena train+dev para ajustar sus centros.
    measured, model, tr, dv = evaluar_configuracion(spaces["train"], spaces["dev"], k, df.loc[masks["dev"], "category"].values, Namespace(**manifest["configuracion"]))
    row = curve.loc[curve.k.eq(k)].iloc[0]
    if not measured["eligible"] or not np.isclose(measured["silhouette"], float(row.silhouette_dev), atol=1e-8):
        raise ValueError("El codo no supera los controles o no reproduce dev.")
    stability = []
    # ESTABILIDAD: se repite el ajuste con train y otras semillas; ARI compara sus asignaciones dev.
    for seed in (1, 2):
        other = KMeansDocumentosValidos(k, seed, model.n_init, model.max_iter).fit(spaces["train"]).predict(spaces["dev"])
        good = dv >= 0
        stability.append(float(adjusted_rand_score(dv[good], other[good])))
    stability_mean = float(np.mean(stability))
    print(f"Codo k={k}; Silhouette dev={measured['silhouette']:.6f}; estabilidad={stability_mean:.6f}", flush=True)
    # CONTROL DEL FINAL: no publica el k del codo si no alcanza el umbral de estabilidad; no fuerza grupos de igual tamaño.
    if stability_mean < manifest["configuracion"]["min_stability"]:
        raise ValueError("El codo no supera el umbral de estabilidad; no se publica.")
    record = old | measured | dict(experiment_id=f"{old['experiment_id']}_K{k:02d}", k=k, selected="yes", stability_ari=stability_mean, stability_seeds="0,1,2",
        configuration_key=digest(dict(parent=old["configuration_key"], k=k, policy="codo_train_2_20")),
        hyperparameters=old["hyperparameters"].replace(f"k={old['k']},", f"k={k},"), selection_stage="codo_train_2_20")
    pipeline = Pipeline(list(pipeline.steps[:-1]) + [("km", model)])
    # La decisión está congelada: test se transforma únicamente después de los controles.
    # TEST DEL FINAL POR CODO: se transforma únicamente después de congelar k y superar los controles dev.
    spaces["test"] = pipeline[:-1].transform(df.loc[masks["test"], "text"].tolist())
    labels = {"train": tr, "dev": dv, "test": model.predict(spaces["test"])}
    metrics, assignments = [], []
    for split in ("train", "dev", "test"):
        part = df.loc[masks[split]]; lab = labels[split]; valid = lab >= 0
        metrics.append(dict(split=split, documents=len(part), represented_documents=int(valid.sum()), coverage=float(valid.mean()),
            sizes=json.dumps(np.bincount(lab[valid], minlength=k).tolist()), silhouette=float(silhouette_score(spaces[split][valid], lab[valid])),
            ari=float(adjusted_rand_score(part.category.values[valid], lab[valid])), nmi=float(normalized_mutual_info_score(part.category.values[valid], lab[valid])),
            experiment_id=record["experiment_id"], run_id=manifest["run_id"]))
        for doc_id, group in zip(part.document_id, lab, strict=True):
            assignments.append(dict(document_id=doc_id, split=split, cluster_id=int(group), represented=bool(group >= 0), experiment_id=record["experiment_id"],
                run_id=manifest["run_id"], **{"method/configuration": f"{record['normalization']}; {record['representation']}; L2; SVD={record['svd_components']}; k={k}; codo train; run={manifest['run_id']}"}))
    lexical = pipeline[:4].transform(df.loc[masks["train"], "text"].tolist())
    terms = pipeline.named_steps["vect"].get_feature_names_out()
    train = df.loc[masks["train"]].reset_index(drop=True).copy(); train["cluster_id"] = tr
    distances = euclidean_distances(spaces["train"], model.cluster_centers_)
    interpretation = []
    for group in range(k):
        indices = np.flatnonzero(tr == group)
        means = np.asarray(lexical[indices].mean(axis=0)).ravel()
        top = [str(terms[i]) for i in np.argsort(means)[::-1][:10] if means[i] > 0]
        nearest = indices[np.argsort(distances[indices, group])[:2]]
        counts = train.iloc[indices].category.value_counts()
        interpretation.append(dict(cluster_id=group, size=len(indices), top_words=", ".join(top), representative_document_ids=", ".join(train.iloc[nearest].document_id),
            dominant_category=f"{counts.index[0]} ({100 * counts.iloc[0] / len(indices):.1f}%)", experiment_id=record["experiment_id"], run_id=manifest["run_id"]))
    stage = resultados / ".adopcion_codo_temporal"
    if stage.exists():
        raise ValueError("Existe una publicación pendiente: revisar antes de continuar.")
    stage.mkdir()
    try:
        table = pd.read_csv(run / "01_experimentacion/clustering_experiments.tsv", sep="\t", keep_default_na=False)
        table["selected"] = "no"
        table = pd.concat([table, pd.DataFrame([record])], ignore_index=True)
        guardar_atomico(stage / "01_experimentacion/clustering_experiments.tsv", table)
        baseline = table.loc[table.configuration_role.eq("baseline")].sort_values("silhouette", ascending=False).iloc[0]
        guardar_atomico(stage / "01_experimentacion/baseline_comparison.tsv", pd.DataFrame([dict(baseline_experiment_id=baseline.experiment_id,
            baseline_silhouette=baseline.silhouette, baseline_eligible=baseline.eligible, champion_experiment_id=record["experiment_id"], champion_silhouette=record["silhouette"],
            silhouette_delta=record["silhouette"] - float(baseline.silhouette), note="Final por codo sobre representación seleccionada; no maximiza Silhouette global.")]))
        guardar_atomico(stage / "02_asignaciones/clustering_results.tsv", pd.DataFrame(assignments))
        interp = stage / "03_interpretacion"
        guardar_atomico(interp / "clustering_metrics.tsv", pd.DataFrame(metrics))
        guardar_atomico(interp / "cluster_interpretation.tsv", pd.DataFrame(interpretation))
        lines = ["# Interpretación final: nueve clústeres", "", "k se adopta del codo train; tamaños y representantes corresponden a train. -1 significa sin representación.", ""]
        for r in interpretation:
            lines += [f"## Clúster {r['cluster_id']}: {r['size']} noticias", "Términos: " + r["top_words"], "Referencia externa: " + r["dominant_category"]]
            for doc_id in r["representative_document_ids"].split(", "):
                lines.append(f"- {doc_id}: {train.set_index('document_id').loc[doc_id, 'text']}")
        guardar_atomico(interp / "cluster_interpretation.md", "\n\n".join(lines) + "\n")
        guardar_atomico(interp / "contingency_table.txt", "CLÚSTER VS CATEGORÍA TRAIN (referencia externa)\n\n" + pd.crosstab(train.cluster_id, train.category, margins=True).to_string())
        guardar_atomico(interp / "selected_configuration.json", record)
        joblib.dump(pipeline, interp / "pipeline_kmeans.joblib")
        if not np.array_equal(joblib.load(interp / "pipeline_kmeans.joblib").predict(df.loc[masks['dev'], 'text'].tolist()), dv):
            raise ValueError("El modelo serializado no reproduce dev.")
        adoption = dict(estado="complete", fecha_utc=datetime.now(timezone.utc).isoformat(), base_experiment=old, k_final=k, criterion="codo_train_2_20",
            fit_split="train", validation_split="dev", test_used_for_selection=False, stability_seed_aris=stability,
            codigo_sha256=sha(Path(__file__)), previous_pipeline_sha256=summary["pipeline_sha256"], final_pipeline_sha256=sha(interp / "pipeline_kmeans.joblib"),
            diagnostic_curve_sha256=sha(resultados / "04_analisis_k/analisis_k.tsv"), elapsed_seconds=time.monotonic() - started,
            note="La representación proviene del barrido completo; k se adopta después mediante el codo. Test ya tuvo una evaluación histórica con k=12 y no es un holdout nuevo.")
        manifest.update(ganador=record, metricas=metrics, criterio="Representación del barrido general; k por codo de inercia train 2..20 con controles dev y estabilidad",
            configuraciones_barrido=1470, configuraciones_registradas=len(table), evaluadas=len(table), adopcion_codo=adoption)
        for source in stage.rglob("*"):
            if source.is_file():
                relative = source.relative_to(stage)
                for destination in (run / relative, resultados / relative):
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, destination)
        guardar_atomico(run / "manifest.json", manifest)
        guardar_atomico(resultados / "run_manifest.json", manifest)
    finally:
        if stage.resolve().parent != resultados:
            raise ValueError("Temporal fuera del directorio de resultados.")
        shutil.rmtree(stage)
    print(json.dumps(dict(k=k, experiment=record['experiment_id'], metrics=metrics, stability=stability_mean), ensure_ascii=False, indent=2), flush=True)
    return manifest


# PUNTO DE ENTRADA: primero barrido, después codo y adopción, y finalmente curvas del modelo vigente.
# k es NÚMERO DE CLÚSTERES, no número de pliegues; se conserva la partición fija train/dev/test.
if __name__=="__main__":
    parser=build_parser(); args=parser.parse_args()
    if len(args.ks)!=len(set(args.ks)) or any(k<2 for k in args.ks): parser.error("ks debe contener enteros distintos >=2")
    if any(len(getattr(args,name))!=len(set(getattr(args,name))) for name in ("normalizaciones","representaciones","ngramas")): parser.error("Las listas de configuraciones no deben contener duplicados")
    if args.min_clusters<2 or args.min_df<1 or args.n_init<1 or args.max_iter<1 or args.threads<1 or args.stability_candidates<0 or args.min_available_mb<0: parser.error("Parámetros enteros fuera de rango")
    if not 0<args.min_coverage<=1 or not 0<args.max_cluster_share<1 or not 0<=args.min_cluster_fraction<1 or not 0<=args.max_editorial_fraction<=1 or not 0<args.max_df<=1: parser.error("Proporciones fuera de rango")
    if not 0<=args.min_stability<=1 or args.max_features<0: parser.error("Estabilidad o vocabulario fuera de rango")
    with threadpool_limits(limits=args.threads):
        run = ejecutar_agrupamiento(args)
        if not args.no_publish and (RESULTADOS_DIR / "run_manifest.json").exists():
            manifest = json.loads((RESULTADOS_DIR / "run_manifest.json").read_text(encoding="utf-8"))
            if run.name == manifest["run_id"]:
                if manifest.get("adopcion_codo", {}).get("estado") != "complete":
                    ejecutar_analisis_k()
                    adoptar_codo()
                else:
                    adoptar_codo()  # Verifica compatibilidad sin volver a medir test.
                ejecutar_analisis_k()
