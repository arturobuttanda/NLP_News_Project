"""Selecciona casos mal clasificados por el modelo campeón en el conjunto dev

Conserva hasta doce casos diversos y añade evidencia léxica y revisión humana
Este programa no reajusta el modelo ni cambia sus hiperparámetros
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
from train_classifiers import cargar_y_auditar_etiquetas

TASK_DIR = Path(__file__).resolve().parents[1]
RESULTADOS_DIR = TASK_DIR / "resultados"
METRICAS_DIR = RESULTADOS_DIR / "02_metricas_y_predicciones"
REPORTES_DIR = RESULTADOS_DIR / "03_reportes"
ERRORES_DIR = RESULTADOS_DIR / "04_analisis_errores"


def evidencia_lexica(pipeline, text, gold, pred):
    """Devuelve términos favorables a la predicción frente a la categoría real"""
    clf = pipeline.named_steps["clf"]
    clases = list(clf.classes_)
    a, b = clases.index(pred), clases.index(gold)
    matrix = pipeline[:3].transform([text])
    if "l2_pre" in pipeline.named_steps:
        matrix = normalize(matrix)
    pesos = clf.coef_ if hasattr(clf, "coef_") else clf.feature_log_prob_
    if pesos.shape[0] == 1:
        pesos = np.vstack([-pesos[0], pesos[0]])
    diferencia = pesos[a] - pesos[b]
    if "svd" in pipeline.named_steps:
        diferencia = diferencia @ pipeline.named_steps["svd"].components_
    contribuciones = matrix.multiply(diferencia).tocsr()
    vocabulario = pipeline.named_steps["vect"].get_feature_names_out()
    orden = np.argsort(contribuciones.data)[::-1]
    palabras = [str(vocabulario[contribuciones.indices[i]]) for i in orden if contribuciones.data[i] > 0][:5]
    return ", ".join(palabras)


def analizar_errores():
    """Selecciona hasta doce errores diversos y registra las métricas del campeón"""
    preds_path = METRICAS_DIR / "classification_predictions.tsv"
    metrics_path = METRICAS_DIR / "classification_metrics.tsv"
    if not preds_path.exists() or not metrics_path.exists():
        raise FileNotFoundError("Primero debes ejecutar train_classifiers.py")
    df_metrics = pd.read_csv(metrics_path, sep="\t", keep_default_na=False)
    # Identificar el mejor modelo en dev por Macro-F1
    dev_metrics = df_metrics[df_metrics["split"] == "dev"]
    if dev_metrics.empty:
        raise ValueError("No hay métricas dev para seleccionar al campeón")
    best_row = dev_metrics.sort_values(by="macro_f1", ascending=False, kind="stable").iloc[0]
    best_exp = best_row["experiment_id"]
    best_model = best_row["model"]
    champion_metrics = {m: float(best_row[m]) for m in ("accuracy", "macro_precision", "macro_recall", "macro_f1")}
    print(f"Analizando errores de dev: {best_model} ({best_exp})", flush=True)
    df_preds = pd.read_csv(preds_path, sep="\t", dtype=str, keep_default_na=False)
    df_best_preds = df_preds[(df_preds["experiment_id"] == best_exp) & (df_preds["split"] == "dev")].copy()
    # Se consulta la misma tabla etiquetada usada para construir las matrices
    df_docs = cargar_y_auditar_etiquetas()
    merged = pd.merge(df_best_preds, df_docs, on="document_id", how="left", validate="one_to_one", suffixes=("", "_corpus"), indicator=True)
    dev_ids = set(df_docs.loc[df_docs["split"] == "dev", "document_id"])
    if set(df_best_preds.document_id) != dev_ids or not merged._merge.eq("both").all() or not merged.split_corpus.eq("dev").all() or not merged.gold_label.eq(merged.category).all():
        raise ValueError("Las predicciones dev no corresponden al corpus y sus etiquetas")
    # Filtrar discrepancias
    errores = merged[merged["gold_label"] != merged["predicted_label"]].copy()
    total_dev = len(df_best_preds)
    total_errores = len(errores)
    tasa_error = 100 * total_errores / total_dev
    # Selección intencional de hasta doce casos diversos
    # Primero se cubren categorías reales, después pares de confusión sin repetir IDs
    seleccion = []
    vistos_ids, vistos_pares = set(), set()
    indices = []
    for categoria in sorted(errores.gold_label.unique()):
        indices.append(errores.loc[errores.gold_label.eq(categoria)].index[0])
    indices += errores.index.tolist()
    for posicion in indices:
        err = errores.loc[posicion]
        par = (err.gold_label, err.predicted_label)
        if err.document_id in vistos_ids:
            continue
        if len(seleccion) >= len(errores.gold_label.unique()) and par in vistos_pares:
            continue
        seleccion.append(err)
        vistos_ids.add(err.document_id)
        vistos_pares.add(par)
        if len(seleccion) >= 12:
            break
    for _, err in errores.iterrows():
        if len(seleccion) >= min(12, total_errores):
            break
        if err.document_id not in vistos_ids:
            seleccion.append(err)
            vistos_ids.add(err.document_id)
    ERRORES_DIR.mkdir(parents=True, exist_ok=True)
    manual_path = ERRORES_DIR / "revision_manual.json"
    manual = json.loads(manual_path.read_text(encoding="utf-8")) if manual_path.exists() else {}
    familia = best_row.get("model_family", str(best_model).split("+")[0])
    model_path = REPORTES_DIR / f"pipeline_dev_{familia}.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Falta el pipeline dev del campeón: {model_path}")
    pipeline = joblib.load(model_path)
    casos_seleccionados = []
    for err in seleccion:
        if pipeline.predict([err.text])[0] != err.predicted_label:
            raise ValueError(f"El pipeline no reproduce la predicción dev de {err.document_id}")
        revision = manual.get(err.document_id, {})
        if revision and (revision.get("gold_label") != err.gold_label or revision.get("predicted_label") != err.predicted_label):
            raise ValueError("La revisión manual pertenece a otra predicción")
        observaciones = []
        if "doi" in err.text.lower():
            observaciones.append("El texto base contiene DOI editorial")
        if len(err.text.split()) < 10:
            observaciones.append("Texto muy breve")
        if len(err.text.split()) > 250:
            observaciones.append("Descripción extensa")
        casos_seleccionados.append({"document_id": err.document_id, "gold_label": err.gold_label, "predicted_label": err.predicted_label, "fuente": err.get("source", ""), "titulo_y_texto": err.text, "url": err.get("url", ""), "model": best_model, "experiment_id": best_exp, **champion_metrics, "dev_documents": total_dev, "dev_errors": total_errores, "dev_error_rate": tasa_error, "terminos_favor_prediccion": evidencia_lexica(pipeline, err.text, err.gold_label, err.predicted_label), "observaciones": "; ".join(observaciones), "posible_causa": revision.get("posible_causa", "Revisar ambigüedad de texto y etiqueta RSS; la evidencia léxica no demuestra por sí sola una causa"), "revision_manual": bool(revision)})
    columnas = ["document_id", "gold_label", "predicted_label", "fuente", "titulo_y_texto", "url", "model", "experiment_id", "accuracy", "macro_precision", "macro_recall", "macro_f1", "dev_documents", "dev_errors", "dev_error_rate", "terminos_favor_prediccion", "observaciones", "posible_causa", "revision_manual"]
    df_casos = pd.DataFrame(casos_seleccionados, columns=columnas)
    df_casos.to_csv(ERRORES_DIR / "error_analysis.tsv", sep="\t", index=False)
    pares = errores.groupby(["gold_label", "predicted_label"]).size().reset_index(name="count").sort_values("count", ascending=False)
    pares.to_csv(ERRORES_DIR / "confusion_pairs.tsv", sep="\t", index=False)
    lineas = ["# Errores del campeón en dev", "", f"Experimento {best_exp}: {total_errores}/{total_dev} errores ({tasa_error:.2f} %)", "Las métricas repetidas son globales, no calificaciones por documento", ""]
    for caso in casos_seleccionados:
        lineas += [f"## {caso['document_id']}: {caso['gold_label']} -> {caso['predicted_label']}", caso["titulo_y_texto"], f"Términos favorables: {caso['terminos_favor_prediccion']}", f"Observaciones: {caso['observaciones']}", f"Posible causa: {caso['posible_causa']}", f"Revisión manual: {caso['revision_manual']}", ""]
    (ERRORES_DIR / "error_analysis.md").write_text("\n".join(lineas), encoding="utf-8")
    print(f"Selección de {len(df_casos)} casos entre {total_errores} errores dev ({tasa_error:.2f} %)", flush=True)
    return df_casos


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        analizar_errores()
