"""Consola integrada para los resultados descargados de Colab"""
from pathlib import Path
import argparse
import zipfile
import numpy as np
from utilidades import leer_tsv, leer_json


def extraer_zip(path, target):
    """Rechaza rutas que intenten salir del directorio de trabajo"""
    target = Path(target).resolve()
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path) as z:
        for member in z.infolist():
            destination = (target / member.filename).resolve()
            if not destination.is_relative_to(target):
                raise ValueError("El ZIP contiene una ruta fuera de su carpeta")
        z.extractall(target)


def preparar_resultados(input_zip, embeddings_zip, bert_zip, work):
    """Reúne datos, índice semántico y modelo BERT en una sola carpeta portable"""
    work = Path(work)
    extraer_zip(input_zip, work)
    root = work / "fase3"
    for path in [embeddings_zip, bert_zip]:
        extraer_zip(path, root)
    return root


class Aplicacion:
    def __init__(self, root):
        self.root = Path(root)
        self.raw = leer_tsv(self.root / "datos/news_raw_corpus.tsv")
        self.lex_config = leer_json(self.root / "datos/baseline_lexical_configuration.json")
        self.semantic = self.lexical = self.predictor = None

    def buscar(self, query, method):
        """Usa description o el campo fijado antes del benchmark, sin filtrar por categoría"""
        if not query.strip():
            raise ValueError("La consulta está vacía")
        # === [DIAPO 21 - Celda 6] Búsqueda semántica por similitud coseno (índice + consulta) ===
        if method == "semantico":
            from sentence_transformers import SentenceTransformer
            if self.semantic is None:
                config = leer_json(self.root / "resultados/embeddings/embedding_settings.json")
                encoder = SentenceTransformer(str(self.root / "modelos/encoder_embeddings"))
                vectors = np.load(self.root / "resultados/embeddings/document_embeddings.npy")
                ids = leer_tsv(self.root / "resultados/embeddings/embedding_document_ids.tsv")
                if self.raw.id.tolist() != ids.document_id.tolist() or vectors.shape[0] != len(self.raw):
                    raise ValueError("El mapa semántico no coincide con el corpus")
                self.semantic = encoder, vectors, ids
            encoder, vectors, ids = self.semantic
            vector = encoder.encode([query], normalize_embeddings=True)[0]
            scores = vectors @ vector
            eligible = ids.eligible.astype(str).str.lower().eq("true").to_numpy()
            scores[~eligible] = -np.inf
        elif method == "lexico":
            from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity
            from normalizacion_lexica import normalize_query
            if self.lexical is None:
                norm = leer_tsv(self.root / "datos/news_normalized_corpus.tsv")
                if norm.id.tolist() != self.raw.id.tolist():
                    raise ValueError("Corpus léxico desalineado")
                ngrams = {"unigram": (1,1), "bigram": (2,2), "both": (1,2)}[self.lex_config["feature"]]
                rep = self.lex_config["representation"]
                vec = TfidfVectorizer(ngram_range=ngrams) if rep == "tfidf" else CountVectorizer(ngram_range=ngrams, binary=rep == "binary")
                matrix = vec.fit_transform(norm[self.lex_config["field"]].tolist())
                self.lexical = vec, matrix
            vec, matrix = self.lexical
            scores = cosine_similarity(vec.transform([normalize_query(query)]), matrix).ravel()
        else:
            raise ValueError("Método válido: lexico o semantico")
        indices = np.argsort(-scores, kind="stable")[:10]
        return self.raw.iloc[indices][["id", "title", "description", "url"]].assign(rank=np.arange(1,11), score=scores[indices])

    def clasificar(self, title, description):
        """Predice una noticia seleccionada o un texto nuevo sin volver a ajustar pesos"""
        from bert import cargar_predictor, predecir_textos
        text = (title + " " + description).strip()
        if not text:
            raise ValueError("El documento está vacío")
        if self.predictor is None:
            self.predictor = cargar_predictor(self.root)
        model, tokenizer, config, device = self.predictor
        labels, _ = predecir_textos([text], model, tokenizer, config, device)
        return labels[0]

    def metricas(self):
        for path in ["embeddings/retrieval_averages.tsv", "bert/classification_comparison.tsv"]:
            print(leer_tsv(self.root / "resultados" / path).to_string(index=False))


def menu(root):
    """Cubre cambio léxico/semántico, Top-10, clasificación y consulta de métricas"""
    app = Aplicacion(root)
    last = None
    while True:
        choice = input("\n1 Léxico | 2 Semántico | 3 Clasificar resultado | 4 Texto nuevo | 5 Métricas | 0 Salir: ").strip()
        try:
            if choice == "0":
                break
            if choice in {"1", "2"}:
                last = app.buscar(input("Consulta: "), "lexico" if choice == "1" else "semantico")
                print(last[["rank", "id", "score", "title"]].to_string(index=False))
            elif choice == "3":
                if last is None:
                    print("Primero realiza una búsqueda")
                    continue
                rank = int(input("Posición 1–10: "))
                if rank not in range(1,11):
                    raise ValueError("La posición debe estar entre 1 y 10")
                row = last.iloc[rank-1]
                print("Categoría BERT:", app.clasificar(row.title, row.description))
            elif choice == "4":
                print("Categoría BERT:", app.clasificar(input("Título: "), input("Descripción: ")))
            elif choice == "5":
                app.metricas()
        except (ValueError, FileNotFoundError, OSError) as exc:
            print("No se pudo completar:", exc)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--datos", type=Path, required=True)
    p.add_argument("--embeddings", type=Path, required=True)
    p.add_argument("--bert", type=Path, required=True)
    p.add_argument("--trabajo", type=Path, default=Path(__file__).resolve().parents[1] / "ejecucion")
    args = p.parse_args()
    root = preparar_resultados(args.datos, args.embeddings, args.bert, args.trabajo)
    import sys
    sys.path.insert(0, str(root / "programas"))
    menu(root)
