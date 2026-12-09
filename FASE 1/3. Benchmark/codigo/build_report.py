"""Genera el informe de Fase I a partir de la corrida activa y sus métricas reales"""
from pathlib import Path
from html import escape
from datetime import datetime
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.pagesizes import A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak

BASE = Path(__file__).resolve().parents[1]
PROJECT_DIR = BASE.parent
RESULTS = BASE / "resultados"


def main():
    # Se selecciona la mejor configuración de la comparación actual, sin reutilizar informes antiguos
    comparison = pd.read_csv(RESULTS / "comparison.tsv", sep="\t").sort_values(
        ["nDCG@10", "P@10", "content", "feature", "representation"],
        ascending=[False, False, True, True, True],
    )
    best = comparison.iloc[0]
    baseline = RESULTS / "title" if best["content"] == "title" else RESULTS
    baseline = baseline / best["feature"] / best["representation"]
    queries = pd.read_csv(BASE / "data/queries.tsv", sep="\t")
    metrics = pd.read_csv(baseline / "evaluation_results.tsv", sep="\t")
    details = pd.read_csv(baseline / "query_results.tsv", sep="\t", keep_default_na=False)
    normalized = pd.read_csv(baseline / "normalized_queries.tsv", sep="\t", keep_default_na=False)
    qrels = pd.read_csv(BASE / "data/qrels.tsv", sep="\t")
    norm_dir = PROJECT_DIR / "2. Normalizacion"
    raw = pd.read_csv(norm_dir / "data/raw/news_raw_corpus.tsv", sep="\t", keep_default_na=False)
    processed = pd.read_csv(norm_dir / "resultados/processed/news_normalized_corpus.tsv", sep="\t", keep_default_na=False).set_index("id")
    categories = raw.category.value_counts().rename_axis("category").reset_index(name="documents")
    sources = raw.source.value_counts().rename_axis("source").reset_index(name="documents")
    categories.to_csv(RESULTS / "category_distribution.tsv", sep="\t", index=False)
    sources.to_csv(RESULTS / "source_distribution.tsv", sep="\t", index=False)
    summary = metrics.merge(queries, on="query_id", validate="one_to_one")
    fields = ["P@10", "R@10", "F1@10", "RR", "nDCG@10"]
    means = metrics[fields].mean()
    chosen = f"{best['content']} / {best['feature']} / {best['representation']}"
    stamp = datetime.now().astimezone().isoformat(timespec="seconds")
    styles = getSampleStyleSheet()
    styles["BodyText"].fontSize = 8.8
    styles["BodyText"].leading = 11
    styles["BodyText"].spaceAfter = 0
    styles["Heading2"].fontSize = 11
    styles["Heading2"].leading = 14
    styles["Heading2"].spaceBefore = 5
    styles["Heading2"].spaceAfter = 4
    cell_style = ParagraphStyle("Cell", fontName="Helvetica", fontSize=7.5, leading=9.5, splitLongWords=True)
    story, md = [], []

    def para(text, style="BodyText"):
        story.append(Paragraph(escape(str(text)), styles[style]))
        story.append(Spacer(1, 5))
        md.append(("# " if style == "Title" else "## " if style == "Heading1" else "### " if style == "Heading2" else "") + str(text) + "\n")

    def table(frame):
        display = frame.copy()
        for col in display.select_dtypes(include="number"):
            if not pd.api.types.is_integer_dtype(display[col]):
                display[col] = display[col].map(lambda x: f"{x:.4f}")
        data = [list(display.columns)] + display.astype(str).values.tolist()
        widths = [523 / len(data[0])] * len(data[0])
        wrapped = [[Paragraph(escape(str(value)), cell_style) for value in row] for row in data]
        t = Table(wrapped, colWidths=widths, repeatRows=1, hAlign="LEFT")
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE8EF")),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ("GRID", (0, 0), (-1, -1), .25, colors.HexColor("#BCCBD5")),
        ]))
        story.extend([t, Spacer(1, 10)])
        md.append("| " + " | ".join(map(str, data[0])) + " |")
        md.append("| " + " | ".join(["---"] * len(data[0])) + " |")
        md.extend("| " + " | ".join(map(str, row)) + " |" for row in data[1:])
        md.append("")

    para("Recuperación de noticias - Fase I", "Title")
    para("Hernandez Espinoza Ricardo; Espinoza Diaz Diana Karen; Robles Lozano Byron; Saenz Buttanda Hector Arturo; Zurita Salinas Diamanda Abigail")
    para(f"Informe generado desde las salidas activas: {stamp}")
    para("Corpus y procesamiento", "Heading1")
    para(f"{len(raw):,} noticias, {raw.source.nunique()} fuentes y {raw.category.nunique()} categorías. Se reutilizó el corpus existente de 6,637 noticias, sin ejecutar otra recolección. Los IDs y metadatos se conservan; {raw.description.eq('').sum()} descripciones originales están vacías y permanecen como tales.")
    table(categories)
    para("El pipeline normaliza título y descripción con spaCy en_core_web_sm: limpieza de caracteres y fragmentos de navegación, filtrado de palabras funcionales por POS y lematización en minúsculas. La consulta usa las mismas reglas. Se vectorizan title y description por separado, con unigramas, bigramas o ambos y representaciones de frecuencia, binaria y TF-IDF. La recuperación ordena por coseno; los empates conservan el orden del corpus.")
    para("Benchmark y limitaciones", "Heading1")
    para(f"Se conservaron {len(queries)} consultas (cinco por nivel) y {len(qrels)} juicios sobre {qrels.document_id.nunique()} documentos. Hay cinco temas con tres formulaciones; las consultas por tema comparten juicios y no son independientes. Los documentos no juzgados reciben relevancia cero por convención del evaluador: ampliar el corpus no amplía automáticamente los juicios. La tabla de candidatos no modifica qrels.")
    story.append(PageBreak())
    para("Comparación de configuraciones", "Heading1")
    para(f"Se ejecutaron {len(comparison)} configuraciones: dos campos por tres tipos de n-gramas por tres representaciones. Cada una evalúa quince consultas con diez resultados. La selección descriptiva usa nDCG@10, después P@10 y un desempate por nombre; no existe aquí un conjunto independiente para validar esa elección.")
    table(comparison)
    para(f"Mejor configuración de esta corrida: {chosen}")
    para("P@10 = relevantes recuperados / 10; R@10 = recuperados / relevantes juzgados; F1@10 es su media armónica. RR = inverso de la posición del primer relevante en Top-10 y su media es MRR. nDCG@10 usa ganancias 2^relevancia - 1 y descuento log2(rank+1), normalizadas por el orden ideal. relevance > 0 cuenta como relevante.")
    story.append(PageBreak())
    para("Métricas del mejor resultado", "Heading1")
    table(metrics)
    table(pd.DataFrame([means], index=["MEAN"]).rename_axis("query_id").reset_index())
    para("Promedios por dificultad", "Heading2")
    table(summary.groupby("difficulty_level")[fields].mean().reset_index())
    para("Los promedios pertenecen al ranking con mayor nDCG de esta corrida; no se copiaron de la evaluación sobre 2,157 noticias. Los TSV conservan mayor precisión que las tablas del PDF.")
    ordered = summary.sort_values(["nDCG@10", "P@10", "query_id"], ascending=[False, False, True])
    for heading, subset in [("Cinco consultas con mejor desempeño relativo", ordered.head(5)), ("Cinco consultas con peor desempeño relativo", ordered.tail(5))]:
        story.append(PageBreak())
        para(heading, "Heading1")
        for row in subset.itertuples():
            qid = row.query_id
            m = metrics[metrics.query_id == qid].iloc[0]
            hits = details[details.query_id == qid]
            judgments = qrels[qrels.query_id == qid]
            relevant = set(judgments.loc[judgments.relevance > 0, "document_id"])
            norm_query = normalized.loc[normalized.query_id == qid, "normalized_query"].iloc[0]
            first = hits.iloc[0]
            overlap = sorted(set(str(norm_query).split()) & set(processed.loc[first.id, best["content"]].split()))
            first_rel = judgments.loc[judgments.document_id == first.id, "relevance"]
            para(f"{qid} | nivel {row.difficulty_level} | {row.query}", "Heading2")
            para(f"P@10={m['P@10']:.4f}; R@10={m['R@10']:.4f}; nDCG@10={m['nDCG@10']:.4f}. Consulta normalizada: {norm_query}.")
            para(f"Primer resultado: {first.id}, {first.raw_title}. Relevancia juzgada: {int(first_rel.iloc[0]) if len(first_rel) else 0}; aciertos juzgados: {len(set(hits.id) & relevant)} de 10. Términos compartidos con el primer resultado: {', '.join(overlap) or '(ninguno)' }.")
            missing = judgments[(judgments.relevance > 0) & ~judgments.document_id.isin(hits.id)]
            if len(missing):
                did = missing.iloc[0].document_id
                title = raw.loc[raw.id == did, "title"].iloc[0]
                para(f"Relevante fuera del Top-10: {did}, {title}. La coincidencia léxica ponderada y la longitud compiten con otros artículos; esta evidencia no demuestra por sí sola la causa del error.")
    para("Archivos generados", "Heading1")
    para("comparison.tsv compara las 18 configuraciones; rankings.tsv y evaluation_results.tsv de raíz corresponden a la mejor. Cada configuración conserva rankings, métricas por consulta, resumen global, resumen por dificultad, consultas normalizadas y resultados con texto y URL. models contiene los vectorizadores y matrices regenerados. category_distribution.tsv y source_distribution.tsv describen el corpus. Este informe está disponible en PDF y REPORT_STAGE_1.md. Los programas, consultas y juicios originales se conservan; las salidas de corridas anteriores se eliminaron.")
    def footer(c, doc):
        c.setFont("Helvetica", 8)
        c.drawString(36, 20, "Proyecto PLN - Fase I - corpus 6,637 noticias")
        c.drawRightString(A4[0] - 36, 20, str(doc.page))
    SimpleDocTemplate(str(RESULTS / "informe_resultados.pdf"), pagesize=A4, title="Fase I - Corpus 6637", rightMargin=36, leftMargin=36, topMargin=35, bottomMargin=36).build(story, onFirstPage=footer, onLaterPages=footer)
    (RESULTS / "REPORT_STAGE_1.md").write_text("\n".join(md), encoding="utf-8")
    print(RESULTS / "informe_resultados.pdf")


if __name__ == "__main__":
    main()
