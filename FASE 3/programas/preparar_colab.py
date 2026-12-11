"""Prepara las entradas portables de Colab sin descargar ni entrenar modelos"""
from pathlib import Path
import ast
import shutil
import tempfile
import zipfile
import numpy as np
import pandas as pd
from utilidades import leer_tsv, guardar_tsv, guardar_json, metricas_clasificacion

ROOT = Path(__file__).resolve().parents[2]
FASE3 = ROOT / "FASE 3"


def preparar():
    # La fuente actual de Fase I y la de Fase II deben contener las mismas noticias
    f1 = ROOT / "FASE 1"
    prep = ROOT / "FASE 2/2. Preprocesamiento (Scrapper, Normalizacion, Vectorial)"
    sup = ROOT / "FASE 2/3. Fase Supervisada y No Supervisada/Supervisada/resultados"
    raw = leer_tsv(f1 / "1. Scrapper/news_raw_corpus.tsv")
    raw2 = leer_tsv(prep / "Programas/Corpus/news_raw_corpus.tsv")
    norm = leer_tsv(f1 / "2. Normalizacion/resultados/processed/news_normalized_corpus.tsv")
    labeled = leer_tsv(prep / "resultados/1. Combinado/1. Ind Tokenizado/N-gramas/labeled_documents.tsv")
    if not raw.equals(raw2) or len(raw) != 6637 or raw.id.duplicated().any():
        raise ValueError("Los corpus de Fase I y II deben coincidir en las 6,637 noticias")
    if raw.id.tolist() != norm.id.tolist():
        raise ValueError("Fase I tiene un índice normalizado distinto")
    corpus = raw.rename(columns={"id": "document_id"}).merge(
        labeled[["document_id", "category", "split"]], on="document_id", validate="one_to_one", suffixes=("", "_split"), how="left"
    )
    if not corpus.category.eq(corpus.category_split).all() or corpus.split.isna().any():
        raise ValueError("Cambió una categoría o falta la partición de un documento")
    if corpus.split.value_counts().to_dict() != {"train": 4645, "dev": 996, "test": 996}:
        raise ValueError("No se conservan los splits de Fase II")
    categories = sorted(corpus.category.unique())
    if len(categories) != 10:
        raise ValueError("Se requieren diez categorías")
    label2id = {label: i for i, label in enumerate(categories)}
    corpus["label_id"] = corpus.category.map(label2id)
    # === [DIAPO 23 - Paso 1] Entrada combinada: título + descripción originales ===
    # BERT recibe texto original, no el texto normalizado ni las matrices TF-IDF
    corpus["text"] = (corpus.title + " " + corpus.description).str.strip()
    if corpus.text.str.strip().eq("").any():
        raise ValueError("Hay documentos sin título ni descripción")
    corpus = corpus[["document_id", "title", "description", "text", "category", "label_id", "split", "source", "url"]]
    comparison = leer_tsv(f1 / "3. Benchmark/resultados/comparison.tsv").sort_values(
        ["nDCG@10", "P@10", "content", "feature", "representation"], ascending=[False, False, True, True, True])
    best = comparison.iloc[0]
    benchmark = f1 / "3. Benchmark/resultados"
    best_dir = (benchmark / "title" if best.content == "title" else benchmark) / best.feature / best.representation
    predictions = leer_tsv(sup / "02_metricas_y_predicciones/classification_predictions.tsv")
    predictions = predictions.loc[predictions.split.eq("test")].copy()
    test = corpus.loc[corpus.split.eq("test")]
    joined = test[["document_id", "category"]].merge(predictions, on="document_id", validate="one_to_one", how="outer", indicator=True)
    if not joined._merge.eq("both").all() or not joined.category.eq(joined.gold_label).all():
        raise ValueError("El test tradicional no coincide por ID y etiqueta")
    saved = leer_tsv(sup / "02_metricas_y_predicciones/classification_metrics.tsv")
    saved = saved.loc[saved.split.eq("test")]
    actual = metricas_clasificacion(predictions.gold_label, predictions.predicted_label, categories)
    if len(saved) != 1 or not np.allclose(saved[list(actual)].iloc[0].astype(float), list(actual.values())):
        raise ValueError("Las métricas del baseline supervisado no coinciden con sus predicciones")
    queries = leer_tsv(f1 / "3. Benchmark/data/queries.tsv")
    qrels = leer_tsv(f1 / "3. Benchmark/data/qrels.tsv")
    if len(queries) != 15 or len(qrels) != 180 or not set(qrels.document_id) <= set(raw.id):
        raise ValueError("Benchmark de Fase I incompatible")
    target = FASE3 / "datos_fase3.zip"
    # Se crea una carpeta temporal de preparación que desaparece al cerrar este bloque
    with tempfile.TemporaryDirectory(prefix="pln_colab_") as temp:
        portable = Path(temp) / "fase3"
        data = portable / "datos"
        code = portable / "programas"
        code.mkdir(parents=True)
        guardar_tsv(raw, data / "news_raw_corpus.tsv")
        guardar_tsv(norm, data / "news_normalized_corpus.tsv")
        guardar_tsv(corpus, data / "corpus_bert.tsv")
        guardar_json({"label2id": label2id, "id2label": {str(v): k for k, v in label2id.items()}}, data / "label_mapping.json")
        for name in ["queries.tsv", "qrels.tsv"]:
            shutil.copyfile(f1 / "3. Benchmark/data" / name, data / name)
        shutil.copyfile(best_dir / "rankings.tsv", data / "baseline_lexical_rankings.tsv")
        guardar_tsv(comparison, data / "baseline_retrieval_comparison.tsv")
        guardar_json({"field": str(best.content), "feature": str(best.feature), "representation": str(best.representation)}, data / "baseline_lexical_configuration.json")
        guardar_tsv(predictions, data / "baseline_classification_predictions.tsv")
        guardar_tsv(saved, data / "baseline_classification_metrics.tsv")
        # Se reutilizan las fórmulas del profesor sin reimplementarlas
        shutil.copyfile(f1 / "3. Benchmark/codigo/evaluate_ir_metrics.py", code / "metricas_fase1.py")
        # Copia portátil de las reglas léxicas actuales; importarlas no carga spaCy
        source = (f1 / "3. Benchmark/codigo/information_retrieval.py").read_text(encoding="utf-8-sig")
        tree = ast.parse(source)
        funcs = [ast.get_source_segment(source, n) for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in {"pre_clean_text", "normalize_query"}]
        prefix = 'import re\nimport pandas as pd\nSTOPWORD_POS_TAGS = {"DET", "ADP", "CCONJ", "SCONJ", "PRON", "PART", "AUX"}\nnlp = None\n'
        funcs[1] = funcs[1].replace('    cleaned = pre_clean_text', '    global nlp\n    if nlp is None:\n        import spacy\n        nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])\n    cleaned = pre_clean_text')
        (code / "normalizacion_lexica.py").write_text(prefix + "\n\n".join(funcs), encoding="utf-8")
        for p in (FASE3 / "programas").glob("*.py"):
            if p.name != "preparar_colab.py":
                shutil.copyfile(p, code / p.name)
        shutil.copyfile(FASE3 / "requirements.txt", portable / "requirements.txt")
        summary = {"documents": len(raw), "sources": raw.source.nunique(), "categories": categories,
                   "splits": corpus.split.value_counts().to_dict(), "empty_descriptions": int(raw.description.eq("").sum()),
                   "queries": len(queries), "judgments": len(qrels), "judged_documents": qrels.document_id.nunique(),
                   "retrieval_field": str(best.content), "baseline_test": actual,
                   "note": "Entradas verificadas; no se han generado embeddings ni entrenado BERT"}
        guardar_json(summary, data / "input_summary.json")
        with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for p in sorted(portable.rglob("*")):
                if p.is_file():
                    z.write(p, p.relative_to(Path(temp)))
    print(f"Preparado: {target} ({target.stat().st_size / 1024**2:.2f} MB)")
    print(summary)
    return target


if __name__ == "__main__":
    preparar()
