"""Entrenamiento y optimización supervisada para categorizar noticias

Carga el corpus, compara siete normalizaciones, tres representaciones y siete
selecciones de n-gramas y elige por Macro-F1 en dev
El barrido integrado prueba 1617 configuraciones y dos alternativas SVM con SVD
No ejecuta una segunda búsqueda independiente ni utiliza test para seleccionar
"""
import sys
import time
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import vstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score, make_scorer
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import Normalizer
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

# Transformadores textuales compartidos con la parte no supervisada
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "No Supervisada" / "programas"))
from filtro_tematico import NormalizacionEspecifica, NgramasSeleccionados, ORDENES_NGRAMAS, identidad



TASK_DIR = Path(__file__).resolve().parents[1]
ROOT_DIR = Path(__file__).resolve().parents[3]
PREPROCESSING_RESULTS_DIR = ROOT_DIR / "2. Preprocesamiento (Scrapper, Normalizacion, Vectorial)" / "resultados"
# Ruta de compatibilidad para la representación lematizada vigente
CORPUS_DIR = (
    PREPROCESSING_RESULTS_DIR
    / "1. Combinado"
    / "1.4 Stop words Lematizado"
    / "Frecuencia"
    / "unigramas"
)
# Se conservan estas constantes para aceptar también la estructura histórica
MATRICES_DIR = ROOT_DIR / "fase_2_aprendizaje" / "matrices"
DATA_PROCESSED_DIR = ROOT_DIR / "data" / "processed"
RESULTADOS_DIR = TASK_DIR / "resultados"
EXPERIMENTACION_DIR = RESULTADOS_DIR / "01_experimentacion"
METRICAS_DIR = RESULTADOS_DIR / "02_metricas_y_predicciones"
REPORTES_DIR = RESULTADOS_DIR / "03_reportes"
ERRORES_DIR = RESULTADOS_DIR / "04_analisis_errores"
for carpeta in [EXPERIMENTACION_DIR, METRICAS_DIR, REPORTES_DIR, ERRORES_DIR]:
    # Se asegura que cada grupo de entregables tenga su carpeta
    carpeta.mkdir(parents=True, exist_ok=True)

CORRIDA_ID = "2"
SEMILLA = 0

CATEGORIAS_CANONICAS = {
    "ciencia",
    "cultura_espectaculos",
    "deportes",
    "economia",
    "medio_ambiente",
    "mundo_conflictos",
    "politica",
    "salud",
    "sociedad",
    "tecnologia_ia",
}

NORMALIZACIONES = [
    # Esta lista define las líneas de preprocesamiento comparables
    # La primera variante conserva solo la tokenización y funciona como línea base
    ("1. Combinado/1. Ind Tokenizado", "tokenizado_minimo"),
    ("1. Combinado/1.1 Comb Stop words", "combinado_stop_words"),
    ("1. Combinado/1.2 Comb Lematizado", "combinado_lemas"),
    ("1. Combinado/1.3 Tokenizado Lematizado", "tokenizado_lemas"),
    ("1. Combinado/1.4 Stop words Lematizado", "stopwords_lemas"),
    ("2. Individual/2. Ind Stop words", "solo_stop_words"),
    ("2. Individual/3. Ind Lematizado", "solo_lematizado"),
]
REPRESENTACIONES = [
    ("Binario", "binary"),
    ("Frecuencia", "frecuencia"),
    ("TD IDF", "tfidf"),
]

NGRAMAS_PRIORITARIOS = [
    "unigramas",
    "bigramas",
    "trigramas",
    "unigramas_bigramas",
    "unigramas_trigramas",
    "bigramas_trigramas",
    "unigramas_bigramas_trigramas",
]

#TODO:  7 normalizaciones × 3 rep.vectoriales × 7 n-gramas = 147 
#TODO:  *(4 Naive Bayes + 3 Regresión logística + 4 SVM lineal) + 2 Truncate = 1617 configuraciones supervisadas

def cargar_y_auditar_etiquetas():
    # Carga el corpus etiquetado y audita mapeo, faltantes, ambigüedades y distribución de clases
    # El corpus etiquetado producido por Preprocesamiento es la entrada oficial
    labeled_path = (
        PREPROCESSING_RESULTS_DIR
        / "1. Combinado"
        / "1. Ind Tokenizado"
        / "N-gramas"
        / "labeled_documents.tsv"
    )
    # Compatibilidad con ejecuciones antiguas que usaban data/processed
    if not labeled_path.exists():
        labeled_path = DATA_PROCESSED_DIR / "labeled_documents.tsv"
    if not labeled_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo de datos: {labeled_path}")

    df = pd.read_csv(labeled_path, sep="\t", dtype=str, keep_default_na=False)
    total_inicial = len(df)

    # Detección y tratamiento de faltantes / vacíos / etiquetas fuera de catálogo
    mask_texto_vacio = df["text"].str.strip().eq("")
    mask_cat_vacia = df["category"].str.strip().eq("")
    mask_cat_invalida = ~df["category"].isin(CATEGORIAS_CANONICAS)
    mask_id_duplicado = df["document_id"].duplicated(keep="first")

    faltantes = int((mask_texto_vacio | mask_cat_vacia).sum())
    fuera_catalogo = int(mask_cat_invalida.sum())
    duplicados = int(mask_id_duplicado.sum())

    df = df.loc[~(mask_texto_vacio | mask_cat_vacia | mask_cat_invalida | mask_id_duplicado)].copy()

    print("\n--- AUDITORÍA ---")
    print(f"Documentos cargados: {total_inicial} | Conservados tras limpieza: {len(df)}")
    print(f"Faltantes/vacíos eliminados: {faltantes} | Etiquetas ambiguas/inválidas: {fuera_catalogo} | IDs duplicados: {duplicados}")

    dist_splits = pd.crosstab(df["category"], df["split"], margins=True)[["train", "dev", "test", "All"]]
    print("\nDistribución estratificada por categoría y partición (70% train / 15% dev / 15% test):")
    print(dist_splits.to_string())

    conteo_total = df["category"].value_counts()
    ratio_desbalance = conteo_total.max() / conteo_total.min()
    print(f"\nRatio de desbalance (clase mayoritaria / minoritaria): {ratio_desbalance:.2f}x -> justifica Macro-F1")
    return df


def ajustar_pipelines_con_gridsearch(modelo, parametro, valores, X_train, y_train, X_dev, y_dev):
    """Compara los hiperparámetros de una familia con ajuste en train y puntuación en dev"""
    # Las máscaras separan los datos sin permitir que dev participe en el ajuste
    # El vocabulario y el IDF de estas matrices ya se aprendieron solo con train
    clases = sorted(set(y_train))
    scoring = {"accuracy": make_scorer(accuracy_score), "macro_precision": make_scorer(precision_score, labels=clases, average="macro", zero_division=0), "macro_recall": make_scorer(recall_score, labels=clases, average="macro", zero_division=0), "macro_f1": make_scorer(f1_score, labels=clases, average="macro", zero_division=0)}
    # La validación actual es fija: -1 identifica train y 0 identifica dev
    cv = PredefinedSplit(np.r_[np.full(len(y_train), -1), np.zeros(len(y_dev), dtype=int)])
    grid = GridSearchCV(modelo, {"clf__" + parametro: valores}, cv=cv, scoring=scoring, refit=False, n_jobs=1, error_score=np.nan)
    with warnings.catch_warnings(record=True) as avisos:
        warnings.simplefilter("always")
        grid.fit(vstack([X_train, X_dev]), np.concatenate([y_train, y_dev]))
    return grid.cv_results_, "; ".join(dict.fromkeys(str(a.message) for a in avisos))


def evaluar_modelo(modelo, X_train, y_train, X_dev, y_dev):
    """Entrena un modelo y calcula sus métricas sobre la partición dev"""
    # Se mide únicamente el tiempo de ajuste del clasificador o pipeline recibido
    t0 = time.time()
    modelo.fit(X_train, y_train)
    tiempo_entrenamiento = time.time() - t0
    preds_dev = modelo.predict(X_dev)
    clases = sorted(set(y_train))
    return {"accuracy": float(accuracy_score(y_dev, preds_dev)), "macro_precision": float(precision_score(y_dev, preds_dev, labels=clases, average="macro", zero_division=0)), "macro_recall": float(recall_score(y_dev, preds_dev, labels=clases, average="macro", zero_division=0)), "macro_f1": float(f1_score(y_dev, preds_dev, labels=clases, average="macro", zero_division=0)), "tiempo": tiempo_entrenamiento, "predicciones": preds_dev}


# Parámetros que utiliza el GridSearchCV integrado y la reconstrucción del pipeline
#Para reducir las caracteristicas poco utiles, se filtran los n-gramas que aparecen en menos de 2 documentos 
# y los que aparecen en más del 95% de los documentos.

MIN_DF = 2
# Descarta términos o n-gramas presentes en más del 95 % de los documentos de train
# Dev y test utilizan el vocabulario aprendido sin modificarlo
MAX_DF = 0.95
DIMENSIONES_SVD = (100, 300)
PARAMETROS = {
    "MultinomialNB": ("alpha", [0.01, 0.1, 0.5, 1.0]),
    "LogisticRegression": ("C", [1.0, 5.0, 10.0]),
    "LinearSVC": ("C", [0.1, 0.5, 1.0, 2.0]),
}


def crear_vectorizador(rep):
    """Construye binario, frecuencia o TF-IDF sin ajustar todavía el vocabulario"""
    opciones = dict(analyzer=identidad, min_df=MIN_DF, max_df=MAX_DF, max_features=None)
    return TfidfVectorizer(sublinear_tf=True, **opciones) if rep == "tfidf" else CountVectorizer(binary=rep == "binary", **opciones)


def crear_clasificador(familia, valor):
    """Construye el clasificador con alpha o C explícitos y la semilla compartida"""
    # Cada alpha controla el suavizado del clasificador NB
    if familia == "MultinomialNB":
        return MultinomialNB(alpha=valor)
    # Cada C controla la regularización de regresión logística
    if familia == "LogisticRegression":
        return LogisticRegression(C=valor, max_iter=2000, tol=1e-4, random_state=SEMILLA)
    # Cada C controla la regularización de LinearSVC
    if familia == "LinearSVC":
        return LinearSVC(C=valor, max_iter=5000, random_state=SEMILLA)
    raise ValueError(f"Método desconocido: {familia}")


def crear_pipeline(config):
    """Reconstruye un pipeline completo que recibe texto para los ganadores y el reajuste final"""
    familia = config["model_family"]
    pasos = [("texto", NormalizacionEspecifica(config["normalization"])), ("ngramas", NgramasSeleccionados(ORDENES_NGRAMAS[config["ngram"]])), ("vect", crear_vectorizador(config["representation_name"]))]
    if familia != "MultinomialNB":
        pasos.append(("l2_pre", Normalizer()))
    if int(config.get("svd_components", 0)):
        pasos += [("svd", TruncatedSVD(n_components=int(config["svd_components"]), random_state=SEMILLA)), ("l2_post", Normalizer())]
    pasos.append(("clf", crear_clasificador(familia, float(config["parameter_value"]))))
    return Pipeline(pasos)


def ejecutar_experimentos():
    """Ejecuta el barrido completo y guarda los reportes supervisados en las carpetas numeradas"""
    # Se asegura que cada grupo de entregables tenga su carpeta
    for carpeta in [EXPERIMENTACION_DIR, METRICAS_DIR, REPORTES_DIR, ERRORES_DIR]:
        carpeta.mkdir(parents=True, exist_ok=True)
    df_docs = cargar_y_auditar_etiquetas()
    train_mask = df_docs["split"] == "train"
    dev_mask = df_docs["split"] == "dev"
    y_train = df_docs.loc[train_mask, "category"].to_numpy()
    y_dev = df_docs.loc[dev_mask, "category"].to_numpy()
    dev_doc_ids = df_docs.loc[dev_mask, "document_id"].to_numpy()
    classes = sorted(set(y_train))
    registro_experimentos = []
    exp_counter = 1
    # Barrido sistemático de espacios vectoriales disponibles
    # Primer factor: variantes de preprocesamiento
    for norm_dir, norm_label in NORMALIZACIONES:
        tokens = NormalizacionEspecifica(norm_label).fit_transform(df_docs["text"].tolist())
        # Segundo factor: binario, frecuencia y TF-IDF
        for rep_dir, rep_label in REPRESENTACIONES:
            # Tercer factor: combinaciones de unigramas, bigramas y trigramas
            for ngram in NGRAMAS_PRIORITARIOS:
                ocurrencias = NgramasSeleccionados(ORDENES_NGRAMAS[ngram]).transform(tokens)
                vect = crear_vectorizador(rep_label)
                # El vocabulario/vectorización se ajusta solo con train al construir las matrices
                X_train = vect.fit_transform([ocurrencias[i] for i in np.flatnonzero(train_mask)]).astype(np.float64).tocsr()
                X_dev = vect.transform([ocurrencias[i] for i in np.flatnonzero(dev_mask)]).astype(np.float64).tocsr()
                # Se ajusta y compara cada familia de clasificador
                for familia, (parametro, valores) in PARAMETROS.items():
                    pasos = [] if familia == "MultinomialNB" else [("l2", Normalizer())]
                    modelo = Pipeline(pasos + [("clf", crear_clasificador(familia, valores[0]))])
                    resultados, avisos = ajustar_pipelines_con_gridsearch(modelo, parametro, valores, X_train, y_train, X_dev, y_dev)
                    for i, valor in enumerate(valores):
                        reg = {"experiment_id": f"C{exp_counter:04d}", "task": "classification", "normalization": norm_label, "representation": f"{rep_label} {ngram}", "representation_name": rep_label, "ngram": ngram, "method": familia, "model_family": familia, "parameter_name": parametro, "parameter_value": valor, "svd_components": 0, "hyperparameters": f"{parametro}={valor}, row_norm={'none' if familia == 'MultinomialNB' else 'l2'}", "selected": "no", "is_champion": False, "configuration_role": "baseline" if norm_label == "tokenizado_minimo" else "processed", "fit_seconds": float(resultados["mean_fit_time"][i]), "warnings": avisos}
                        exp_counter += 1
                        for metrica in ("accuracy", "macro_precision", "macro_recall", "macro_f1"):
                            valor_metrica = float(resultados["mean_test_" + metrica][i])
                            reg[metrica] = valor_metrica if np.isfinite(valor_metrica) else None
                        reg["status"] = "evaluated" if reg["macro_f1"] is not None else "error"
                        reg["dev_metric"] = f"macro-F1={reg['macro_f1']:.12f}" if reg["macro_f1"] is not None else "error"
                        registro_experimentos.append(reg)
                print(f"Configuraciones evaluadas: {len(registro_experimentos)} | {norm_label} | {rep_label} {ngram}", flush=True)
    validos = [r for r in registro_experimentos if r["status"] == "evaluated"]
    if not validos:
        raise RuntimeError("Ninguna configuración pudo evaluarse")
    # 4. Experimento con Reducción de Dimensionalidad (TruncatedSVD)
    # Se parte de la mejor configuración de LinearSVC para comparar el efecto de SVD
    mejor_svm = max((r for r in validos if r["model_family"] == "LinearSVC"), key=lambda r: r["macro_f1"])
    # Se compara el efecto de dos tamaños de proyección SVD
    for componentes in DIMENSIONES_SVD:
        reg = dict(mejor_svm, experiment_id=f"C{exp_counter:04d}", method="LinearSVC+SVD", svd_components=componentes, hyperparameters=f"C={mejor_svm['parameter_value']}, n_components={componentes}, row_norm=l2_pre+l2_post")
        exp_counter += 1
        try:
            res = evaluar_modelo(crear_pipeline(reg), df_docs.loc[train_mask, "text"].tolist(), y_train, df_docs.loc[dev_mask, "text"].tolist(), y_dev)
            reg.update({k: v for k, v in res.items() if k not in {"predicciones", "tiempo"}}, fit_seconds=res["tiempo"], status="evaluated", dev_metric=f"macro-F1={res['macro_f1']:.12f}")
        except ValueError as error:
            reg.update(status="error", accuracy=None, macro_precision=None, macro_recall=None, macro_f1=None, dev_metric="error", warnings=str(error))
        registro_experimentos.append(reg)
    # Marcar los seleccionados
    # Solo se marcan como seleccionados los mejores de cada algoritmo
    # Macro-F1 decidido sobre dev es el único criterio de mejor por familia
    mejores_por_algoritmo = {}
    for familia in PARAMETROS:
        ganador = max((r for r in registro_experimentos if r["model_family"] == familia and r["status"] == "evaluated"), key=lambda r: r["macro_f1"])
        ganador["selected"] = "yes"
        mejores_por_algoritmo[familia] = {"f1": ganador["macro_f1"], "exp": ganador}
    campeon_exp = max((m["exp"] for m in mejores_por_algoritmo.values()), key=lambda r: r["macro_f1"])
    campeon_exp["is_champion"] = True
    pd.DataFrame(registro_experimentos).to_csv(EXPERIMENTACION_DIR / "experiments.tsv", sep="\t", index=False)
    pd.DataFrame([m["exp"] for m in mejores_por_algoritmo.values()]).to_csv(EXPERIMENTACION_DIR / "grid_search_summary.tsv", sep="\t", index=False)
    (EXPERIMENTACION_DIR / "best_configuration.json").write_text(json.dumps(campeon_exp, ensure_ascii=False, indent=2), encoding="utf-8")
    metricas_rows, preds_rows, per_class_list, cm_text_blocks, report_text_blocks = [], [], [], [], []
    for algo, datos in mejores_por_algoritmo.items():
        e = datos["exp"]
        pipeline = crear_pipeline(e)
        res = evaluar_modelo(pipeline, df_docs.loc[train_mask, "text"].tolist(), y_train, df_docs.loc[dev_mask, "text"].tolist(), y_dev)
        if not np.isclose(res["macro_f1"], e["macro_f1"], atol=1e-8):
            raise RuntimeError(f"El pipeline de {algo} no reproduce su evaluación dev")
        # Guardar classification_metrics.tsv para los mejores de cada algoritmo
        metricas_rows.append({"experiment_id": e["experiment_id"], "model": e["method"], "model_family": algo, "split": "dev", **{k: res[k] for k in ("accuracy", "macro_precision", "macro_recall", "macro_f1")}})
        # Guardar classification_predictions.tsv para los mejores de cada algoritmo
        for doc_id, gold, pred in zip(dev_doc_ids, y_dev, res["predicciones"], strict=True):
            preds_rows.append({"experiment_id": e["experiment_id"], "model": e["method"], "document_id": doc_id, "gold_label": gold, "predicted_label": pred, "split": "dev"})
        # Generar reportes por clase (classification_report completo) y matrices de confusión
        reporte = classification_report(y_dev, res["predicciones"], labels=classes, target_names=classes, digits=4, zero_division=0)
        report_text_blocks.append(f"=== {algo} {e['experiment_id']} DEV ===\n{reporte}\n")
        detalle = classification_report(y_dev, res["predicciones"], labels=classes, output_dict=True, zero_division=0)
        for cat in classes:
            per_class_list.append({"experiment_id": e["experiment_id"], "model": e["method"], "split": "dev", "category": cat, "precision": detalle[cat]["precision"], "recall": detalle[cat]["recall"], "f1_score": detalle[cat]["f1-score"], "support": int(detalle[cat]["support"])})
        cm = pd.DataFrame(confusion_matrix(y_dev, res["predicciones"], labels=classes), index=classes, columns=classes)
        cm_text_blocks.append(f"=== {algo} {e['experiment_id']} DEV ===\n{cm.to_string()}\n")
        joblib.dump(pipeline, REPORTES_DIR / f"pipeline_dev_{algo}.joblib")
    pd.DataFrame(metricas_rows).to_csv(METRICAS_DIR / "classification_metrics.tsv", sep="\t", index=False)
    pd.DataFrame(preds_rows).to_csv(METRICAS_DIR / "classification_predictions.tsv", sep="\t", index=False)
    pd.DataFrame(per_class_list).to_csv(METRICAS_DIR / "per_class_metrics.tsv", sep="\t", index=False)
    (REPORTES_DIR / "dev_classification_reports.txt").write_text("\n".join(report_text_blocks), encoding="utf-8")
    (REPORTES_DIR / "confusion_matrices.txt").write_text("\n".join(cm_text_blocks), encoding="utf-8")
    base = max((r for r in validos if r["normalization"] == "tokenizado_minimo"), key=lambda r: r["macro_f1"], default=None)
    pd.DataFrame([{"baseline_experiment_id": base["experiment_id"] if base else None, "baseline_macro_f1": base["macro_f1"] if base else None, "champion_experiment_id": campeon_exp["experiment_id"], "champion_macro_f1": campeon_exp["macro_f1"], "macro_f1_delta": campeon_exp["macro_f1"] - base["macro_f1"] if base else None, "note": "Comparación de configuraciones completas"}]).to_csv(EXPERIMENTACION_DIR / "baseline_comparison.tsv", sep="\t", index=False)
    return {"mejores": mejores_por_algoritmo, "campeon": campeon_exp, "classes": classes}


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        ejecutar_experimentos()

