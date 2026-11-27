"""Evaluación final del modelo campeón sobre la partición test

Reajusta el pipeline completo con train + dev sin incorporar test
La configuración se selecciona por Macro-F1 dev y se conserva fija
Guarda métricas, predicciones, resultados por clase y matriz de confusión test
"""
import json
from builtins import FileNotFoundError
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from threadpoolctl import threadpool_limits
from train_classifiers import cargar_y_auditar_etiquetas, crear_pipeline

TASK_DIR = Path(__file__).resolve().parents[1]
RESULTADOS_DIR = TASK_DIR / "resultados"
EXPERIMENTACION_DIR = RESULTADOS_DIR / "01_experimentacion"
METRICAS_DIR = RESULTADOS_DIR / "02_metricas_y_predicciones"
REPORTES_DIR = RESULTADOS_DIR / "03_reportes"


def evaluar_en_test():
    """Reentrena el campeón con train+dev y conserva una evaluación test ya completada"""
    exp_path = EXPERIMENTACION_DIR / "experiments.tsv"
    metrics_path = METRICAS_DIR / "classification_metrics.tsv"
    preds_path = METRICAS_DIR / "classification_predictions.tsv"


    if not exp_path.exists():
        raise FileNotFoundError("Primero debes ejecutar train_classifiers.py")
    df_exp = pd.read_csv(exp_path, sep="\t", keep_default_na=False)
    # Selección global: solo se consideran los mejores marcados por familia
    seleccionados = df_exp[df_exp["selected"] == "yes"].copy()


    if seleccionados.empty:
        raise ValueError("No hay ganadores de familia seleccionados")
    # Seleccionar el mejor candidato por el Macro-F1 registrado en dev
    # Se usa el valor numérico completo, no la cadena redondeada de dev_metric
    seleccionados["f1_val"] = pd.to_numeric(seleccionados["macro_f1"], errors="raise")
    campeon_row = seleccionados.sort_values(by="f1_val", ascending=False, kind="stable").iloc[0] #El campeon al ordenarlo queda en 1ra posicion
    campeon_id = campeon_row["experiment_id"]
    metodo = campeon_row["method"]
    config = campeon_row.to_dict()
    config.pop("f1_val", None)
    # Las etiquetas y el orden de filas provienen del mismo corpus etiquetado
    df_docs = cargar_y_auditar_etiquetas()
    train_mask = df_docs["split"] == "train"
    dev_mask = df_docs["split"] == "dev"
    test_mask = df_docs["split"] == "test"
    # Unión estricta: se concatenan train y dev, pero test permanece fuera del ajuste
    fit_mask = train_mask | dev_mask
    y_train_dev = df_docs.loc[fit_mask, "category"].to_numpy()
    y_test = df_docs.loc[test_mask, "category"].to_numpy()
    test_doc_ids = df_docs.loc[test_mask, "document_id"].to_numpy()
    fit_doc_ids = df_docs.loc[fit_mask, "document_id"].tolist()
    classes = sorted(set(y_train_dev))
    if set(fit_doc_ids) & set(test_doc_ids):
        raise ValueError("Se encontraron documentos test dentro del ajuste final")
    model_path = REPORTES_DIR / "pipeline_final.joblib"
    fit_path = REPORTES_DIR / "final_fit.json"
    # Reconstrucción del modelo con hiperparámetros óptimos
    # crear_pipeline toma el alpha o C de parameter_value y conserva la representación elegida
    modelo_final = crear_pipeline(config)
    # Si ya hay una evaluación test completa del mismo modelo, no se repite
    if model_path.exists() and fit_path.exists() and metrics_path.exists() and preds_path.exists():
        fit_guardado = json.loads(fit_path.read_text(encoding="utf-8"))
        metricas_guardadas = pd.read_csv(metrics_path, sep="\t", keep_default_na=False)
        predicciones_guardadas = pd.read_csv(preds_path, sep="\t", dtype=str, keep_default_na=False)
        test_guardado = predicciones_guardadas.loc[predicciones_guardadas["split"] == "test"]
        fila_test = metricas_guardadas.loc[metricas_guardadas["split"] == "test"]
        pipeline_guardado = joblib.load(model_path)
        mismos_pasos = [n for n, _ in pipeline_guardado.steps] == [n for n, _ in modelo_final.steps]
        mismos_parametros = mismos_pasos and all(type(pipeline_guardado.named_steps[n]) is type(paso) and pipeline_guardado.named_steps[n].get_params(deep=False) == paso.get_params(deep=False) for n, paso in modelo_final.steps)
        mismos_ids = test_guardado.document_id.is_unique and set(test_guardado.document_id) == set(test_doc_ids)
        mismas_etiquetas = mismos_ids and test_guardado.set_index("document_id").loc[test_doc_ids, "gold_label"].tolist() == y_test.tolist()
        if mismos_parametros and mismas_etiquetas and set(fit_guardado.get("fit_document_ids", [])) == set(fit_doc_ids) and fit_guardado.get("test_en_fit") is False and len(fila_test) == 1:
            print(f"Test ya evaluado para {campeon_id}; se conserva el resultado existente", flush=True)
            return fila_test.iloc[0].to_dict()
    print(f"Ajustando {metodo} ({campeon_id}) con {len(fit_doc_ids)} documentos train + dev", flush=True)
    # Los hiperparámetros congelados se usan, pero el modelo final aprende una vez más
    # Aquí se reajustan también vocabulario, IDF y SVD cuando corresponda
    modelo_final.fit(df_docs.loc[fit_mask, "text"].tolist(), y_train_dev)
    y_pred_test = modelo_final.predict(df_docs.loc[test_mask, "text"].tolist())
    # Métricas finales
    acc_test = float(accuracy_score(y_test, y_pred_test))
    prec_test = float(precision_score(y_test, y_pred_test, labels=classes, average="macro", zero_division=0))
    rec_test = float(recall_score(y_test, y_pred_test, labels=classes, average="macro", zero_division=0))
    f1_test = float(f1_score(y_test, y_pred_test, labels=classes, average="macro", zero_division=0))
    # Actualizar classification_metrics.tsv
    df_metrics = pd.read_csv(metrics_path, sep="\t", keep_default_na=False)
    # Eliminar fila test si ya existiera
    df_metrics = df_metrics[df_metrics["split"] != "test"]
    test_metric_row = {"experiment_id": "test", "selected_experiment_id": campeon_id, "model": metodo, "model_family": config["model_family"], "split": "test", "accuracy": acc_test, "macro_precision": prec_test, "macro_recall": rec_test, "macro_f1": f1_test}
    pd.concat([df_metrics, pd.DataFrame([test_metric_row])], ignore_index=True).to_csv(metrics_path, sep="\t", index=False)
    # Actualizar classification_predictions.tsv
    df_preds = pd.read_csv(preds_path, sep="\t", dtype=str, keep_default_na=False)
    df_preds = df_preds[df_preds["split"] != "test"]
    # Se conserva una fila por noticia del conjunto test
    test_preds_rows = []
    for doc_id, gold, pred in zip(test_doc_ids, y_test, y_pred_test, strict=True):
        # Cada fila conserva el ID, la etiqueta real y la predicción final
        test_preds_rows.append({"experiment_id": "test", "selected_experiment_id": campeon_id, "model": metodo, "document_id": doc_id, "gold_label": gold, "predicted_label": pred, "split": "test"})
    pd.concat([df_preds, pd.DataFrame(test_preds_rows)], ignore_index=True).to_csv(preds_path, sep="\t", index=False)
    # Reporte por clase en test
    reporte = classification_report(y_test, y_pred_test, labels=classes, target_names=classes, digits=4, zero_division=0)
    REPORTES_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTES_DIR / "test_classification_report.txt").write_text(reporte, encoding="utf-8")
    detalle = classification_report(y_test, y_pred_test, labels=classes, output_dict=True, zero_division=0)
    per_class_path = METRICAS_DIR / "per_class_metrics.tsv"
    per_class = pd.read_csv(per_class_path, sep="\t", keep_default_na=False)
    per_class = per_class.loc[per_class["split"] != "test"]
    nuevas = [{"experiment_id": "test", "model": metodo, "split": "test", "category": cat, "precision": detalle[cat]["precision"], "recall": detalle[cat]["recall"], "f1_score": detalle[cat]["f1-score"], "support": int(detalle[cat]["support"])} for cat in classes]
    pd.concat([per_class, pd.DataFrame(nuevas)], ignore_index=True).to_csv(per_class_path, sep="\t", index=False)
    # Matriz de confusión en test (reemplaza bloque previo de test si existiera)
    cm_df = pd.DataFrame(confusion_matrix(y_test, y_pred_test, labels=classes), index=classes, columns=classes)
    cm_path = REPORTES_DIR / "confusion_matrices.txt"
    contenido_previo = cm_path.read_text(encoding="utf-8") if cm_path.exists() else ""
    for marcador in ("=== EVALUACION FINAL TEST ===", "=== Matriz de Confusión Final en TEST"):
        contenido_previo = contenido_previo.split(marcador)[0].rstrip()
    cm_path.write_text(contenido_previo + f"\n\n=== Matriz de Confusión Final en TEST - {metodo} ===\n" + cm_df.to_string() + "\n", encoding="utf-8")
    joblib.dump(modelo_final, model_path)
    fit_path.write_text(json.dumps({"fit_document_ids": fit_doc_ids, "test_en_fit": False, "selected_experiment_id": campeon_id}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(reporte, flush=True)
    return test_metric_row


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        evaluar_en_test()
