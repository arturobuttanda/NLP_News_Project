"""Generación y evaluación semántica; solo se ejecuta al llamar generar_y_evaluar"""
from pathlib import Path
import time
import numpy as np
import pandas as pd
from utilidades import (leer_tsv, guardar_tsv, leer_json, guardar_json, cargar_datos,
                        evaluar_recuperacion, entorno)

METRICS = ["P_at_10", "R_at_10", "F1_at_10", "RR", "nDCG_at_10"]
CHECKPOINT = "sentence-transformers/all-mpnet-base-v2"
MAX_LENGTH = 384
CHUNK_OVERLAP = 64


def dividir_en_chunks(text, tokenizer, max_length=MAX_LENGTH, overlap=CHUNK_OVERLAP):
    """Divide textos largos en ventanas solapadas de tokens; textos cortos se conservan intactos"""
    content_window = max_length - 2  # reserva 2 tokens especiales (<s>, </s>)
    token_ids = tokenizer(text, add_special_tokens=False, truncation=False, padding=False)["input_ids"]
    if len(token_ids) <= content_window:
        return [text], len(token_ids) + 2
    stride = max(1, content_window - overlap)
    chunks = []
    for start in range(0, len(token_ids), stride):
        piece = token_ids[start:start + content_window]
        if not piece:
            break
        decoded = tokenizer.decode(piece, skip_special_tokens=True).strip()
        if decoded:
            chunks.append(decoded)
        if start + content_window >= len(token_ids):
            break
    return (chunks or [text]), len(token_ids) + 2


def ordenar_top10(scores, document_ids):
    """Ordena cosenos con desempate estable por el orden del corpus de Fase I"""
    indices = np.argsort(-np.asarray(scores), kind="stable")[:10]
    if len(indices) != 10 or not np.isfinite(np.asarray(scores)[indices]).all():
        raise ValueError("No hay diez candidatos con puntuaciones finitas")
    return [{"document_id": str(document_ids[i]), "rank": rank, "score": float(scores[i])}
            for rank, i in enumerate(indices, 1)]


def comparar_rankings(root, rankings):
    """Evalúa con las fórmulas de Fase I y calcula diferencias sin modificar qrels"""
    root = Path(root)
    data, out = root / "datos", root / "resultados/embeddings"
    queries = leer_tsv(data / "queries.tsv")
    qrels = leer_tsv(data / "qrels.tsv")
    frames = []
    for name, ranks in [("Stage_I_lexical", leer_tsv(data / "baseline_lexical_rankings.tsv")),
                        ("Stage_III_embeddings", rankings)]:
        frame = evaluar_recuperacion(ranks, qrels)
        frame.insert(1, "model", name)
        frames.append(frame)
    comparison = pd.concat(frames, ignore_index=True)
    guardar_tsv(comparison, out / "retrieval_comparison.tsv")
    enriched = comparison.merge(queries[["query_id", "difficulty_level"]], on="query_id", validate="many_to_one")
    averages = []
    for model, group in enriched.groupby("model"):
        averages.append({"model": model, "scope": "global", "difficulty_level": "all", "queries": len(group), **group[METRICS].mean().to_dict()})
        for level, part in group.groupby("difficulty_level"):
            averages.append({"model": model, "scope": "difficulty", "difficulty_level": level, "queries": len(part), **part[METRICS].mean().to_dict()})
    averages = pd.DataFrame(averages).rename(columns={"RR": "MRR"})
    guardar_tsv(averages, out / "retrieval_averages.tsv")
    lex, sem = (frame.set_index("query_id")[METRICS] for frame in frames)
    delta = (sem - lex).add_prefix("delta_").reset_index().merge(queries, on="query_id")
    guardar_tsv(delta, out / "retrieval_differences.tsv")
    # La diferencia global y por dificultad se conserva también como tabla explícita
    avg_lex = averages[averages.model.eq("Stage_I_lexical")].set_index(["scope", "difficulty_level"])
    avg_sem = averages[averages.model.eq("Stage_III_embeddings")].set_index(["scope", "difficulty_level"])
    avg_fields = ["P_at_10", "R_at_10", "F1_at_10", "MRR", "nDCG_at_10"]
    guardar_tsv((avg_sem[avg_fields] - avg_lex[avg_fields]).add_prefix("delta_").reset_index(), out / "retrieval_average_differences.tsv")
    # Elegir tres casos distintos, incluyendo mejora y ausencia de mejora cuando existan
    picked = []
    for subset in [delta[delta.delta_nDCG_at_10 > 0].sort_values("delta_nDCG_at_10", ascending=False),
                   delta[delta.delta_nDCG_at_10 <= 0].sort_values("delta_nDCG_at_10"),
                   delta.assign(absolute=delta.delta_nDCG_at_10.abs()).sort_values("absolute", ascending=False)]:
        for qid in subset.query_id:
            if qid not in picked:
                picked.append(qid)
                break
    for qid in delta.query_id:
        if len(picked) >= 3:
            break
        if qid not in picked:
            picked.append(qid)
    cases = delta[delta.query_id.isin(picked)].copy()
    cases["outcome"] = np.select([cases.delta_nDCG_at_10 > 0, cases.delta_nDCG_at_10 < 0], ["mejora", "empeora"], default="sin_cambio")
    cases["explanation"] = "PENDIENTE: contrastar títulos, IDs, posiciones y relevancia juzgada; no inferir causas solo con la métrica"
    guardar_tsv(cases, out / "retrieval_cases.tsv")
    case_rows = []
    for model, rs in [("lexical", leer_tsv(data / "baseline_lexical_rankings.tsv")), ("embeddings", rankings)]:
        hits = rs[rs.query_id.isin(picked)].copy()
        hits["model"] = model
        hits = hits.merge(qrels, on=["query_id", "document_id"], how="left")
        hits["relevance"] = hits.relevance.fillna(0).astype(int)
        case_rows.append(hits)
    raw = leer_tsv(data / "news_raw_corpus.tsv").rename(columns={"id": "document_id"})
    guardar_tsv(pd.concat(case_rows).merge(raw[["document_id", "title", "description", "url"]], on="document_id", validate="many_to_one"), out / "retrieval_case_documents.tsv")
    guardar_json({"improved_queries": int((delta.delta_nDCG_at_10 > 0).sum()),
                  "unchanged_queries": int((delta.delta_nDCG_at_10 == 0).sum()),
                  "worsened_queries": int((delta.delta_nDCG_at_10 < 0).sum()),
                  "judgments_frozen": True, "human_case_explanations_pending": True}, out / "analysis_status.json")
    return comparison, averages


def generar_y_evaluar(root, batch_size=32):
    """Descarga el encoder y genera vectores en GPU de Colab, sin fine-tuning"""
    import torch
    from sentence_transformers import SentenceTransformer
    from huggingface_hub import model_info
    if not torch.cuda.is_available():
        raise RuntimeError("Activa una GPU en Colab antes de ejecutar esta celda")
    torch.manual_seed(0)
    np.random.seed(0)
    root = Path(root)
    raw, _, _ = cargar_datos(root)
    config = leer_json(root / "datos/baseline_lexical_configuration.json")
    field = config["field"]
    out = root / "resultados/embeddings"
    out.mkdir(parents=True, exist_ok=True)
    queries = leer_tsv(root / "datos/queries.tsv")
    guardar_tsv(queries[["query_id"]].assign(field=field), out / "query_fields.tsv")
    start = time.perf_counter()
    # Se resuelve y registra la revisión exacta una vez para documentos y consultas
    revision = model_info(CHECKPOINT).sha
    encoder = SentenceTransformer(CHECKPOINT, revision=revision, device="cuda")
    encoder.max_seq_length = MAX_LENGTH
    texts = raw[field].astype(str).tolist()
    eligible = raw[field].str.strip().ne("").to_numpy()
    lengths = np.zeros(len(raw), dtype=int)
    chunk_counts = np.zeros(len(raw), dtype=int)
    flat_chunks = []
    chunk_doc_indices = []
    for idx, (text, is_eligible) in enumerate(zip(texts, eligible)):
        if not is_eligible:
            continue
        chunks, n_tokens = dividir_en_chunks(text, encoder.tokenizer, MAX_LENGTH, CHUNK_OVERLAP)
        lengths[idx] = n_tokens
        chunk_counts[idx] = len(chunks)
        flat_chunks.extend(chunks)
        chunk_doc_indices.extend([idx] * len(chunks))
    dim = encoder.get_sentence_embedding_dimension()
    doc_start = time.perf_counter()
    chunk_vectors = encoder.encode(flat_chunks, batch_size=batch_size,
                                   normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True)
    doc_seconds = time.perf_counter() - doc_start
    vectors = np.zeros((len(raw), dim), dtype=np.float32)
    np.add.at(vectors, chunk_doc_indices, chunk_vectors)
    norms = np.linalg.norm(vectors[eligible], axis=1, keepdims=True)
    if (norms <= 0).any():
        raise ValueError("Norma cero inesperada al agregar chunks")
    vectors[eligible] = vectors[eligible] / norms
    q_start = time.perf_counter()
    qvectors = encoder.encode(queries["query"].tolist(), batch_size=batch_size,
                              normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=True)
    q_seconds = time.perf_counter() - q_start
    if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors[eligible], axis=1), 1, atol=1e-4):
        raise ValueError("Embeddings inválidos")
    np.save(out / "document_embeddings.npy", vectors)
    np.save(out / "query_embeddings.npy", qvectors)
    guardar_tsv(pd.DataFrame({"row_index": np.arange(len(raw)), "document_id": raw.id,
                              "field": field, "eligible": eligible,
                              "tokens_before_chunking": lengths, "chunks_used": chunk_counts}),
                out / "embedding_document_ids.tsv")
    # Coseno = producto punto porque los vectores no vacíos están normalizados
    scores = qvectors @ vectors.T
    scores[:, ~eligible] = -np.inf
    rows = []
    for i, qid in enumerate(queries.query_id):
        rows.extend({"query_id": qid, **hit} for hit in ordenar_top10(scores[i], raw.id.to_numpy()))
    rankings = pd.DataFrame(rows)
    guardar_tsv(rankings, out / "embeddings_rankings.tsv")
    comparison, averages = comparar_rankings(root, rankings)
    encoder.save(str(root / "modelos/encoder_embeddings"))
    guardar_json({"checkpoint": CHECKPOINT, "revision": revision, "field": field,
                  "dimensions": int(vectors.shape[1]), "documents": len(raw), "batch_size": batch_size,
                  "max_length": MAX_LENGTH, "chunk_overlap": CHUNK_OVERLAP,
                  "long_text_policy": "sliding_window_mean_l2",
                  "normalization": "readable original text; L2 vectors",
                  "empty_field_policy": "zero vector stored; excluded from rankings; never replaced with title",
                  "empty_documents": int((~eligible).sum()),
                  "chunked_documents": int((chunk_counts > 1).sum()),
                  "total_chunks_encoded": int(len(flat_chunks)),
                  "truncated_documents": 0,
                  "query_truncated": int(sum(len(x) > MAX_LENGTH for x in encoder.tokenizer(queries["query"].tolist(), truncation=False)["input_ids"])),
                  "device": torch.cuda.get_device_name(0), "seed": 0,
                  "document_encoding_seconds": doc_seconds, "query_encoding_seconds": q_seconds,
                  "seconds": time.perf_counter() - start,
                  **entorno()}, out / "embedding_settings.json")
    return comparison, averages
