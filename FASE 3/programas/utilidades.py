"""Lectura de datos, métricas y exportación sin ejecutar modelos al importar"""
from pathlib import Path
import importlib.metadata
import json
import platform
import sys
import zipfile
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def leer_tsv(path):
    """Lee IDs y textos sin convertir vacíos o la palabra NA a valores perdidos"""
    return pd.read_csv(path, sep="\t", keep_default_na=False)


def guardar_tsv(df, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, sep="\t", index=False, encoding="utf-8")


def guardar_json(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def leer_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def entorno():
    """Registra versiones reales, sin suponer qué imagen de Colab recibió el usuario"""
    versions = {}
    for name in ["torch", "transformers", "sentence-transformers", "accelerate", "pandas", "numpy", "scikit-learn"]:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return {"python": sys.version, "platform": platform.platform(), "versions": versions}


def cargar_datos(root):
    """Comprueba la identidad del corpus y preserva los splits oficiales"""
    data = Path(root) / "datos"
    raw = leer_tsv(data / "news_raw_corpus.tsv")
    corpus = leer_tsv(data / "corpus_bert.tsv")
    if raw.id.duplicated().any() or corpus.document_id.duplicated().any():
        raise ValueError("IDs duplicados")
    if len(raw) != 6637 or raw.id.tolist() != corpus.document_id.tolist():
        raise ValueError("Se requieren los mismos 6,637 IDs y el orden del corpus original")
    if corpus.split.value_counts().to_dict() != {"train": 4645, "dev": 996, "test": 996}:
        raise ValueError("Las particiones no coinciden con Fase II")
    mapping = leer_json(data / "label_mapping.json")
    if set(corpus.category) != set(mapping["label2id"]):
        raise ValueError("Categorías distintas del catálogo original")
    if not (corpus.label_id == corpus.category.map(mapping["label2id"])).all():
        raise ValueError("Mapeo de etiquetas inconsistente")
    return raw, corpus, mapping


def metricas_clasificacion(gold, predicted, labels):
    """Macro-F1 promedia el F1 de cada clase con el mismo peso"""
    precision, recall, f1, _ = precision_recall_fscore_support(
        gold, predicted, labels=labels, average="macro", zero_division=0
    )
    return {"accuracy": float(accuracy_score(gold, predicted)),
            "macro_precision": float(precision), "macro_recall": float(recall), "macro_f1": float(f1)}


def evaluar_recuperacion(rankings, qrels):
    """Delega en la copia exacta del evaluador de Fase I incluida en el ZIP"""
    from metricas_fase1 import validate, evaluate
    if set(rankings.query_id) != set(qrels.query_id):
        raise ValueError("Faltan consultas en rankings o qrels")
    if len(rankings) != 150 or not np.isfinite(rankings.score).all():
        raise ValueError("Se esperan 150 puntuaciones finitas")
    validate(rankings, qrels)
    df, _ = evaluate(rankings, qrels)
    return df.rename(columns={"P@10": "P_at_10", "R@10": "R_at_10", "F1@10": "F1_at_10", "nDCG@10": "nDCG_at_10"})


def exportar(root, rama):
    """Empaqueta solo resultados y modelo final; excluye cachés y checkpoints temporales"""
    root = Path(root)
    archive = root / f"resultados_{rama}.zip"
    selected = [root / "resultados" / rama, root / "modelos" / ("bert_final" if rama == "bert" else "encoder_embeddings")]
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as z:
        for folder in selected:
            if folder.exists():
                for p in sorted(folder.rglob("*")):
                    if p.is_file() and "__pycache__" not in p.parts:
                        z.write(p, p.relative_to(root))
    return archive
