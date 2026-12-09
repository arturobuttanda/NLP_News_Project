"""Dos ajustes BERT, selección en dev, refit train+dev y evaluación final aislada"""
from pathlib import Path
import gc
import shutil
import time
import numpy as np
import pandas as pd
from utilidades import (leer_tsv, guardar_tsv, leer_json, guardar_json, cargar_datos,
                        metricas_clasificacion, entorno)

CHECKPOINT = "google-bert/bert-base-uncased"
SETTINGS = [
    {"experiment_id": "FT01", "learning_rate": 2e-5, "epochs": 2},
    {"experiment_id": "FT02", "learning_rate": 3e-5, "epochs": 3},
]
COMMON = {"checkpoint": CHECKPOINT, "max_length": 384, "batch_size": 16, "seed": 0,
          "weight_decay": 0.01, "warmup_ratio": 0.1, "gradient_accumulation_steps": 1,
          "max_grad_norm": 1.0, "gradient_checkpointing": True,
          "optimizer": "adamw_torch", "lr_scheduler_type": "linear"}


class TextDataset:
    """Solo contiene tokens y etiquetas; IDs, URL y categorías en texto quedan fuera de X"""
    def __init__(self, frame, tokenizer, max_length):
        self.tokens = tokenizer(frame.text.tolist(), truncation=True, max_length=max_length, padding=False)
        self.labels = frame.label_id.astype(int).tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return {**{key: values[index] for key, values in self.tokens.items()}, "labels": self.labels[index]}


def exigir_gpu():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("Selecciona GPU en Colab; se ha bloqueado el entrenamiento en CPU")
    return torch


def guardar_fila(frame, row, key, path):
    """Actualiza una tabla pequeña después de cada experimento completo"""
    if not frame.empty:
        mask = np.ones(len(frame), dtype=bool)
        for field in key:
            mask &= frame[field].eq(row[field]).to_numpy()
        frame = frame.loc[~mask]
    frame = pd.concat([frame, pd.DataFrame([row])], ignore_index=True)
    guardar_tsv(frame, path)
    return frame


def crear_tokenizador_y_revision(root):
    from transformers import AutoTokenizer
    from huggingface_hub import model_info
    path = Path(root) / "resultados/bert/base_model.json"
    if path.exists():
        info = leer_json(path)
    else:
        info = {"checkpoint": CHECKPOINT, "revision": model_info(CHECKPOINT).sha}
        guardar_json(info, path)
    tokenizer = AutoTokenizer.from_pretrained(info["checkpoint"], revision=info["revision"])
    return tokenizer, info


def medir_longitudes(frame, tokenizer, max_length):
    """Mide truncamiento con el tokenizador, incluyendo tokens especiales"""
    lengths = [len(ids) for ids in tokenizer(frame.text.tolist(), truncation=False, padding=False)["input_ids"]]
    return np.asarray(lengths, dtype=int)


def crear_trainer(root, frame, mapping, tokenizer, base, config, job_name, eval_frame=None):
    """Construye un BERT nuevo; los pesos de FT01 no se transfieren a FT02"""
    torch = exigir_gpu()
    from transformers import AutoModelForSequenceClassification, TrainingArguments, Trainer, DataCollatorWithPadding, set_seed
    set_seed(config["seed"])
    model = AutoModelForSequenceClassification.from_pretrained(
        base["checkpoint"], revision=base["revision"], num_labels=len(mapping["label2id"]),
        label2id=mapping["label2id"], id2label={int(k): v for k, v in mapping["id2label"].items()},
    )
    job = Path(root) / "temporales" / job_name
    job.mkdir(parents=True, exist_ok=True)
    marker = job / "configuracion.json"
    if marker.exists() and leer_json(marker) != config:
        raise ValueError("El checkpoint temporal corresponde a otra configuración; usa una carpeta de trabajo nueva")
    guardar_json(config, marker)
    use_eval = eval_frame is not None
    label_ids = list(range(len(mapping["label2id"])))

    def compute_metrics(eval_pred):
        preds = np.argmax(eval_pred.predictions, axis=-1)
        return metricas_clasificacion(eval_pred.label_ids, preds, label_ids)

    num_epochs = config.get("effective_epochs", config["epochs"]) if not use_eval else config["epochs"]
    args = TrainingArguments(
        output_dir=str(job), num_train_epochs=num_epochs, learning_rate=config["learning_rate"],
        per_device_train_batch_size=config["batch_size"], per_device_eval_batch_size=config["batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        weight_decay=config["weight_decay"], warmup_ratio=config["warmup_ratio"],
        max_grad_norm=config["max_grad_norm"], lr_scheduler_type=config["lr_scheduler_type"], optim=config["optimizer"],
        gradient_checkpointing=config["gradient_checkpointing"], fp16=True,
        seed=config["seed"], data_seed=config["seed"],
        eval_strategy="epoch" if use_eval else "no",
        save_strategy="epoch",
        save_total_limit=2 if use_eval else 1,
        save_safetensors=True,
        load_best_model_at_end=use_eval,
        metric_for_best_model="macro_f1" if use_eval else None,
        greater_is_better=True if use_eval else None,
        logging_steps=50, report_to=[], dataloader_num_workers=0,
    )
    trainer = Trainer(
        model=model, args=args,
        train_dataset=TextDataset(frame, tokenizer, config["max_length"]),
        eval_dataset=TextDataset(eval_frame, tokenizer, config["max_length"]) if use_eval else None,
        compute_metrics=compute_metrics if use_eval else None,
        data_collator=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8),
        processing_class=tokenizer,
    )
    return trainer, job


def ajustar(trainer, job):
    """Reanuda únicamente si existe un checkpoint del mismo experimento"""
    from transformers.trainer_utils import get_last_checkpoint
    previous = get_last_checkpoint(str(job))
    trainer.train(resume_from_checkpoint=previous if previous else None)


def limpiar_job(root, job):
    """Elimina checkpoints temporales terminados, nunca el modelo final"""
    parent = (Path(root) / "temporales").resolve()
    job = Path(job).resolve()
    if job.parent != parent or job.is_symlink():
        raise ValueError("Ruta temporal inesperada")
    shutil.rmtree(job)


def probar_configuraciones(root, common=None):
    """Entrena en 4,645 noticias y selecciona exclusivamente con las 996 de dev"""
    torch = exigir_gpu()
    root = Path(root)
    _, corpus, mapping = cargar_datos(root)
    out = root / "resultados/bert"
    out.mkdir(parents=True, exist_ok=True)
    common = dict(COMMON if common is None else common)
    if common["checkpoint"] != CHECKPOINT:
        raise ValueError("Este diseño compara dos ajustes del mismo BERT")
    experiment_path = out / "fine_tuning_experiments.tsv"
    metric_path = out / "classification_metrics.tsv"
    experiments = leer_tsv(experiment_path) if experiment_path.exists() else pd.DataFrame()
    metrics = leer_tsv(metric_path) if metric_path.exists() else pd.DataFrame()
    # Después de congelar/refit no se permite volver a seleccionar usando el mismo test
    if (out / "final_fit.json").exists():
        raise RuntimeError("El modelo final ya está congelado; no repitas la búsqueda en esta carpeta")
    tokenizer, base = crear_tokenizador_y_revision(root)
    train, dev = corpus[corpus.split.eq("train")], corpus[corpus.split.eq("dev")]
    length_rows = []
    for split, part in [("train", train), ("dev", dev)]:
        lengths = medir_longitudes(part, tokenizer, common["max_length"])
        length_rows.append({"split": split, "documents": len(part), "max_length": common["max_length"],
                            "truncated_documents": int((lengths > common["max_length"]).sum()),
                            "truncation_rate": float((lengths > common["max_length"]).mean())})
    guardar_tsv(pd.DataFrame(length_rows), out / "tokenization_summary.tsv")
    for setting in SETTINGS:
        config = {**common, **setting, "revision": base["revision"]}
        if not experiments.empty and setting["experiment_id"] in set(experiments.experiment_id):
            saved = experiments[experiments.experiment_id.eq(setting["experiment_id"])].iloc[0]
            # No reutilizar una prueba si el usuario cambió batch, longitud u otro parámetro
            recorded = leer_json(out / f"configuration_{setting['experiment_id']}.json")
            if recorded != config:
                raise ValueError("Hay experimentos previos con otra configuración; no se mezclan corridas")
            print("Ya terminado:", saved.experiment_id)
            continue
        start = time.perf_counter()
        trainer, job = crear_trainer(root, train, mapping, tokenizer, base, config, setting["experiment_id"], eval_frame=dev)
        ajustar(trainer, job)
        epoch_rows = [
            {"experiment_id": setting["experiment_id"], "epoch": float(entry["epoch"]),
             "eval_loss": float(entry.get("eval_loss", np.nan)),
             "eval_accuracy": float(entry.get("eval_accuracy", np.nan)),
             "eval_macro_precision": float(entry.get("eval_macro_precision", np.nan)),
             "eval_macro_recall": float(entry.get("eval_macro_recall", np.nan)),
             "eval_macro_f1": float(entry["eval_macro_f1"])}
            for entry in trainer.state.log_history if "eval_macro_f1" in entry
        ]
        if epoch_rows:
            epoch_df = pd.DataFrame(epoch_rows)
            guardar_tsv(epoch_df, out / f"dev_history_{setting['experiment_id']}.tsv")
            best_row = epoch_df.sort_values(["eval_macro_f1", "eval_accuracy", "epoch"], ascending=[False, False, True]).iloc[0]
            best_epoch = int(max(1, round(float(best_row["epoch"]))))
        else:
            best_epoch = int(config["epochs"])
        # Esta predicción usa dev con el mejor checkpoint de época, nunca test; no actualiza pesos
        output = trainer.predict(TextDataset(dev, tokenizer, config["max_length"]))
        if not np.isfinite(output.predictions).all():
            raise ValueError("BERT produjo logits no finitos en dev")
        labels = output.predictions.argmax(axis=1)
        prediction = [mapping["id2label"][str(int(i))] for i in labels]
        scores = metricas_clasificacion(dev.category, prediction, list(mapping["label2id"]))
        guardar_tsv(dev[["document_id", "category"]].rename(columns={"category": "gold_label"}).assign(predicted_label=prediction), out / f"dev_predictions_{setting['experiment_id']}.tsv")
        guardar_json(config, out / f"configuration_{setting['experiment_id']}.json")
        metrics = guardar_fila(metrics, {"experiment_id": setting["experiment_id"], "model": "BERT", "split": "dev", **scores},
                              ["experiment_id", "split"], metric_path)
        experiments = guardar_fila(experiments, {**config, "best_epoch": best_epoch,
                                                 "dev_macro_f1": scores["macro_f1"], "dev_accuracy": scores["accuracy"],
                                                 "selected": "no", "seconds": time.perf_counter()-start}, ["experiment_id"], experiment_path)
        del trainer, output
        gc.collect()
        torch.cuda.empty_cache()
        limpiar_job(root, job)
    if len(experiments) != 2:
        raise ValueError("Faltan las dos configuraciones completas")
    experiments = experiments.sort_values(["dev_macro_f1", "dev_accuracy", "experiment_id"], ascending=[False, False, True])
    selected_id = experiments.iloc[0].experiment_id
    selected_best_epoch = int(experiments.iloc[0]["best_epoch"]) if "best_epoch" in experiments.columns else int(experiments.iloc[0]["epochs"])
    experiments["selected"] = np.where(experiments.experiment_id.eq(selected_id), "yes", "no")
    guardar_tsv(experiments, experiment_path)
    chosen = leer_json(out / f"configuration_{selected_id}.json")
    chosen["effective_epochs"] = selected_best_epoch
    guardar_json(chosen, out / "selected_configuration.json")
    guardar_json({**entorno(), "gpu": torch.cuda.get_device_name(0), "selection": "best-epoch dev macro-F1, then dev accuracy, then experiment ID",
                  "training_documents": len(train), "dev_documents": len(dev), "test_used_for_selection": False}, out / "experiment_environment.json")
    return experiments


def reentrenar_final(root):
    """Reinicializa BERT y ajusta train+dev con la configuración ganadora fija"""
    torch = exigir_gpu()
    root = Path(root)
    _, corpus, mapping = cargar_datos(root)
    out = root / "resultados/bert"
    if (out / "classification_predictions.tsv").exists():
        raise RuntimeError("Test ya evaluado; no se permite reentrenar después de observarlo")
    if (out / "final_fit.json").exists():
        print("El modelo final ya está guardado; no se reentrena otra vez")
        return leer_json(out / "final_fit.json")
    chosen = leer_json(out / "selected_configuration.json")
    experiments = leer_tsv(out / "fine_tuning_experiments.tsv")
    if len(experiments) != 2 or experiments.selected.eq("yes").sum() != 1:
        raise ValueError("La selección no está completa")
    tokenizer, base = crear_tokenizador_y_revision(root)
    train_dev = corpus[corpus.split.isin(["train", "dev"])]
    if len(train_dev) != 5641:
        raise ValueError("Train+dev no contiene 5,641 documentos")
    start = time.perf_counter()
    # Punto exacto del refit: no se usa dev como validación ni test como entrenamiento
    trainer, job = crear_trainer(root, train_dev, mapping, tokenizer, base, chosen, "final")
    ajustar(trainer, job)
    final_dir = root / "modelos/bert_final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    info = {"experiment_id": chosen["experiment_id"], "configuration": chosen, "fit_splits": ["train", "dev"],
            "fit_documents": len(train_dev), "test_documents": 996, "test_used_for_fit": False,
            "seconds": time.perf_counter() - start, "gpu": torch.cuda.get_device_name(0), **entorno()}
    guardar_json(info, out / "final_fit.json")
    del trainer
    gc.collect()
    torch.cuda.empty_cache()
    limpiar_job(root, job)
    return info


def cargar_predictor(root, device=None):
    """Carga los pesos finales y el tokenizador guardados, sin entrenamiento"""
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    root = Path(root)
    config = leer_json(root / "resultados/bert/selected_configuration.json")
    final_dir = root / "modelos/bert_final"
    tokenizer = AutoTokenizer.from_pretrained(str(final_dir), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(final_dir), local_files_only=True)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    return model, tokenizer, config, device


def predecir_textos(texts, model, tokenizer, config, device):
    """Tokeniza por lotes y obtiene clase por argmax, con gradientes desactivados"""
    import torch
    predicted, confidences = [], []
    batch_size = config["batch_size"]
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            tokens = tokenizer(texts[start:start+batch_size], truncation=True,
                               max_length=config["max_length"], padding=True, return_tensors="pt")
            logits = model(**{k: v.to(device) for k, v in tokens.items()}).logits
            if not torch.isfinite(logits).all():
                raise ValueError("BERT produjo logits no finitos en inferencia")
            probability = torch.softmax(logits.float(), dim=-1)
            score, index = probability.max(dim=-1)
            predicted.extend(model.config.id2label[int(i)] for i in index.cpu().tolist())
            confidences.extend(score.cpu().tolist())
    return predicted, confidences


def evaluar_test(root):
    """Predice test una sola vez; reabrir la celda reutiliza las predicciones guardadas"""
    from sklearn.metrics import classification_report, confusion_matrix
    import matplotlib.pyplot as plt
    root = Path(root)
    _, corpus, mapping = cargar_datos(root)
    out = root / "resultados/bert"
    fit_info = leer_json(out / "final_fit.json")
    config = leer_json(out / "selected_configuration.json")
    if fit_info["configuration"] != config or fit_info["test_used_for_fit"]:
        raise ValueError("El modelo final no coincide con la selección congelada")
    test = corpus.loc[corpus.split.eq("test")].copy()
    path = out / "classification_predictions.tsv"
    token_path = out / "test_token_lengths.tsv"
    if path.exists():
        predictions = leer_tsv(path)
        if predictions.document_id.tolist() != test.document_id.tolist() or not predictions.gold_label.eq(test.category.to_numpy()).all():
            raise ValueError("Predicciones guardadas incompatibles con el test actual")
        if not predictions.experiment_id.eq(config["experiment_id"]).all():
            raise ValueError("Las predicciones no pertenecen al experimento seleccionado")
        print("Test ya evaluado: se reutilizan sus predicciones, sin volver a ejecutar el modelo")
        lengths = leer_tsv(token_path).tokens.to_numpy()
    else:
        model, tokenizer, _, device = cargar_predictor(root)
        # Único acceso a los textos test para inferencia, una vez cerrada la selección
        lengths = medir_longitudes(test, tokenizer, config["max_length"])
        inf_start = time.perf_counter()
        labels, confidence = predecir_textos(test.text.tolist(), model, tokenizer, config, device)
        inf_seconds = time.perf_counter() - inf_start
        predictions = pd.DataFrame({"document_id": test.document_id.to_numpy(), "gold_label": test.category.to_numpy(),
                                     "predicted_label": labels, "split": "test", "model": "BERT",
                                     "experiment_id": config["experiment_id"]})
        guardar_tsv(pd.DataFrame({"document_id": test.document_id, "tokens": lengths}), token_path)
        guardar_tsv(pd.DataFrame({"document_id": test.document_id, "softmax_score": confidence}), out / "test_prediction_scores.tsv")
        guardar_json({"documents": len(test), "inference_seconds": inf_seconds,
                      "ms_per_document": 1000.0 * inf_seconds / max(1, len(test)),
                      "device": str(device)}, out / "test_inference_timing.json")
        # Se guarda inmediatamente; las siguientes operaciones solo analizan resultados fijos
        guardar_tsv(predictions, path)
        del model
        gc.collect()
    labels = list(mapping["label2id"])
    score = metricas_clasificacion(predictions.gold_label, predictions.predicted_label, labels)
    metrics = leer_tsv(out / "classification_metrics.tsv")
    metrics = guardar_fila(metrics, {"experiment_id": config["experiment_id"], "model": "BERT", "split": "test", **score},
                          ["experiment_id", "split"], out / "classification_metrics.tsv")
    report = classification_report(predictions.gold_label, predictions.predicted_label, labels=labels, output_dict=True, zero_division=0)
    guardar_tsv(pd.DataFrame([{"category": label, **report[label]} for label in labels]), out / "class_metrics.tsv")
    matrix = confusion_matrix(predictions.gold_label, predictions.predicted_label, labels=labels)
    guardar_tsv(pd.DataFrame(matrix, columns=labels).assign(gold_label=labels)[["gold_label"]+labels], out / "confusion_matrix.tsv")

    def _dibujar_matriz(ax, mat, title, fmt):
        ax.imshow(mat, cmap="Blues", vmin=0, vmax=1 if fmt == ".2f" else None)
        ax.set_xticks(range(len(labels)), labels=labels, rotation=65, ha="right")
        ax.set_yticks(range(len(labels)), labels=labels)
        ax.set_xlabel("Categoría predicha"); ax.set_ylabel("Categoría real"); ax.set_title(title)
        thresh = 0.5 if fmt == ".2f" else mat.max() / 2
        for i in range(len(labels)):
            for j in range(len(labels)):
                text_val = f"{mat[i, j]:{fmt}}"
                ax.text(j, i, text_val, ha="center", va="center", fontsize=8,
                        color="white" if mat[i, j] > thresh else "black")

    fig, ax = plt.subplots(figsize=(10, 8))
    _dibujar_matriz(ax, matrix, "Matriz de confusión BERT (conteos)", "d")
    fig.tight_layout(); fig.savefig(out / "confusion_matrix.png", dpi=160); plt.close(fig)

    matrix_norm = confusion_matrix(predictions.gold_label, predictions.predicted_label, labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=(10, 8))
    _dibujar_matriz(ax, matrix_norm, "Matriz de confusión BERT (normalizada por fila)", ".2f")
    fig.tight_layout(); fig.savefig(out / "confusion_matrix_normalized.png", dpi=160); plt.close(fig)

    # Comparación pareada por ID, nunca por la posición de las filas de dos archivos
    baseline = leer_tsv(root / "datos/baseline_classification_predictions.tsv")
    paired = predictions.merge(baseline[["document_id", "gold_label", "predicted_label"]], on="document_id", validate="one_to_one", suffixes=("", "_baseline"))
    if len(paired) != 996 or not paired.gold_label.eq(paired.gold_label_baseline).all():
        raise ValueError("No coinciden las 996 etiquetas test del baseline")
    base_report = classification_report(paired.gold_label, paired.predicted_label_baseline, labels=labels, output_dict=True, zero_division=0)
    class_comp = pd.DataFrame([
        {"category": label, "support": int(report[label]["support"]),
         "stage2_precision": float(base_report[label]["precision"]), "stage2_recall": float(base_report[label]["recall"]),
         "stage2_f1": float(base_report[label]["f1-score"]),
         "bert_precision": float(report[label]["precision"]), "bert_recall": float(report[label]["recall"]),
         "bert_f1": float(report[label]["f1-score"]),
         "delta_f1": float(report[label]["f1-score"] - base_report[label]["f1-score"])}
        for label in labels
    ])
    guardar_tsv(class_comp, out / "class_comparison.tsv")

    base_norm = confusion_matrix(paired.gold_label, paired.predicted_label_baseline, labels=labels, normalize="true")
    fig, axes = plt.subplots(1, 2, figsize=(19, 8))
    _dibujar_matriz(axes[0], base_norm, "Fase II (LogisticRegression) — normalizada", ".2f")
    _dibujar_matriz(axes[1], matrix_norm, "Fase III (BERT) — normalizada", ".2f")
    fig.tight_layout(); fig.savefig(out / "confusion_matrix_comparison.png", dpi=160); plt.close(fig)
    base_correct = paired.predicted_label_baseline.eq(paired.gold_label)
    bert_correct = paired.predicted_label.eq(paired.gold_label)
    paired["outcome"] = np.select([~base_correct & bert_correct, base_correct & ~bert_correct, base_correct & bert_correct],
                                  ["mejora", "empeora", "ambos_aciertan"], default="ambos_fallan")
    paired = paired.merge(test[["document_id", "title", "description", "text", "url"]], on="document_id", validate="one_to_one")
    guardar_tsv(paired, out / "baseline_bert_cases.tsv")
    baseline_score = metricas_clasificacion(baseline.gold_label, baseline.predicted_label, labels)
    guardar_tsv(pd.DataFrame([{"model": "Stage_II_best", "split": "test", **baseline_score},
                             {"model": "BERT", "split": "test", **score}]), out / "classification_comparison.tsv")
    guardar_tsv(pd.DataFrame([{f"delta_{key}": score[key] - baseline_score[key] for key in score}]), out / "classification_differences.tsv")
    errors = paired.loc[~paired.predicted_label.eq(paired.gold_label)].copy()
    errors = errors.merge(leer_tsv(out / "test_prediction_scores.tsv"), on="document_id", validate="one_to_one")
    errors = errors.merge(pd.DataFrame({"document_id": test.document_id, "tokens": lengths}), on="document_id", validate="one_to_one")
    errors["truncated"] = errors.tokens > config["max_length"]
    errors["explanation"] = "PENDIENTE: explicar con evidencia del texto; truncamiento y score son observaciones, no causas demostradas"
    # Al menos cinco casos, buscando diversidad de clases; si hay menos, se declara
    errors = errors.sort_values("softmax_score", ascending=False)
    representatives = errors.drop_duplicates("gold_label").head(5)
    if len(representatives) < min(5, len(errors)):
        remaining = errors[~errors.document_id.isin(representatives.document_id)]
        representatives = pd.concat([representatives, remaining.head(5-len(representatives))])
    guardar_tsv(errors, out / "all_test_errors.tsv")
    guardar_tsv(representatives, out / "error_analysis_test.tsv")
    length_summary = leer_tsv(out / "tokenization_summary.tsv")
    length_summary = length_summary[~length_summary.split.eq("test")]
    guardar_tsv(pd.concat([length_summary, pd.DataFrame([{"split": "test", "documents": len(test), "max_length": config["max_length"],
                "truncated_documents": int((lengths > config["max_length"]).sum()), "truncation_rate": float((lengths > config["max_length"]).mean())}])]), out / "tokenization_summary.tsv")
    guardar_json({"test_documents": len(test), "test_errors": len(errors), "representative_errors": len(representatives),
                  "outcomes": paired.outcome.value_counts().to_dict(), "human_error_explanations_pending": True,
                  "note": "Si no hay mejora o empeoramiento, declararlo; no inventar casos. Softmax no es confianza calibrada"}, out / "analysis_status.json")
    return metrics, paired.outcome.value_counts()


def _atribucion_gradiente_texto(text, target_label_id, model, tokenizer, max_length, device):
    """Atribución local Gradient × Input para un texto y una clase objetivo (post-hoc)"""
    import torch
    encoded = tokenizer(text, truncation=True, max_length=max_length, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in encoded.items()}
    tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0].tolist())
    with torch.enable_grad():
        embeddings = model.get_input_embeddings()(inputs["input_ids"]).detach().requires_grad_(True)
        kwargs = {k: v for k, v in inputs.items() if k != "input_ids"}
        outputs = model(inputs_embeds=embeddings, **kwargs)
        score = outputs.logits[0, int(target_label_id)]
        grad, = torch.autograd.grad(score, embeddings)
        signed = (grad * embeddings).sum(dim=-1)[0].detach().cpu().numpy()
    # Agrupa subpalabras WordPiece (##) en palabras legibles y excluye tokens especiales
    special = set(tokenizer.all_special_tokens)
    words, scores = [], []
    for tok, val in zip(tokens, signed):
        if tok in special:
            continue
        if tok.startswith("##") and words:
            words[-1] = words[-1] + tok[2:]
            scores[-1] += float(val)
        else:
            words.append(tok)
            scores.append(float(val))
    total_abs = sum(abs(s) for s in scores) or 1e-12
    pairs = [(w, s, abs(s) / total_abs) for w, s in zip(words, scores)]
    pos = sorted([p for p in pairs if p[1] > 0], key=lambda x: -x[1])[:5]
    neg = sorted([p for p in pairs if p[1] < 0], key=lambda x: x[1])[:5]
    pos_str = "; ".join(f"{w} ({s:+.3f}, {n:.2%})" for w, s, n in pos)
    neg_str = "; ".join(f"{w} ({s:+.3f}, {n:.2%})" for w, s, n in neg)
    return pos_str, neg_str


def explicar_errores_gradiente(root, max_paired=3):
    """Inspección post-hoc con Gradient × Input sobre errores representativos y casos pareados"""
    import torch
    root = Path(root)
    out = root / "resultados/bert"
    errors = leer_tsv(out / "error_analysis_test.tsv")
    paired = leer_tsv(out / "baseline_bert_cases.tsv")
    cases = []
    for _, row in errors.iterrows():
        cases.append(("error_representativo", row))
    for outcome in ["mejora", "empeora"]:
        sub = paired[paired.outcome.eq(outcome)].head(max_paired)
        for _, row in sub.iterrows():
            cases.append((outcome, row))
    model, tokenizer, config, device = cargar_predictor(root)
    label2id = {v: int(k) for k, v in model.config.id2label.items()}
    rows = []
    for group, row in cases:
        pred_label = row["predicted_label"]
        pos_str, neg_str = _atribucion_gradiente_texto(
            row["text"], label2id[pred_label], model, tokenizer, config["max_length"], device
        )
        rows.append({
            "document_id": row["document_id"],
            "group": group,
            "gold_label": row["gold_label"],
            "predicted_label": pred_label,
            "baseline_label": row.get("predicted_label_baseline", ""),
            "top_positive_tokens_for_pred": pos_str,
            "top_negative_tokens_for_pred": neg_str,
            "note": "Atribución local Gradient × Input sobre el logit predicho; apoyo descriptivo, no prueba causal",
        })
    result = pd.DataFrame(rows)
    guardar_tsv(result, out / "gradient_input_attributions.tsv")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result
