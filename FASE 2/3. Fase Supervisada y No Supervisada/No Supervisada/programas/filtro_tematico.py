"""Filtro de rasgos de estilo periodístico; conserva el texto original y sus entidades.

Se descartan unigramas genéricos y n-gramas formados solo por marcadores genéricos
o cifras. Un n-grama con contenido se conserva: new york, world cup, covid 19,
year old patient, high energy physics. No se aplica una lista de nombres propios.
"""

MARCADORES=frozenset("""
say says said tell tells told according new year years old ago time times day days
week weeks month months today yesterday tomorrow people world like good come comes
coming make makes made use uses used using get gets got look looks looking thing things
study studies research researcher researchers scientist scientists discover discovers
discovered discovery find finds found finding findings reveal reveals revealed show shows
shown help helps helping surprising surprise hidden unexpected unexpectedly
review reviews opinion editorial podcast podcasts newsletter edition update updates
live blog analysis explained explains high low big small major million billion
""".split())
VARIANTES_FILTRADAS=frozenset({"combinado_stop_words","combinado_lemas","tokenizado_lemas","stopwords_lemas"})


# FUNCIÓN: es_rasgo_tematico
# Recibe un término o n-grama y acepta el rasgo si conserva alguna palabra temática, no solo marcadores genéricos o cifras.
def es_rasgo_tematico(feature):
    words=feature.lower().split()
    return bool(words) and any(word not in MARCADORES and not word.isdecimal() for word in words)


# FUNCIÓN: filtrar_rasgos
# Recibe ocurrencias de n-gramas y devuelve únicamente las aceptadas por el filtro temático, conservando las repeticiones válidas.
def filtrar_rasgos(occurrences):
    return [feature for feature in occurrences if es_rasgo_tematico(feature)]


# Normalización y transformaciones compartidas por los modelos.
"""Limpieza específica reutilizada por ambas tareas; no modifica el preprocesamiento común."""

import html
import re
from functools import lru_cache

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, ClusterMixin
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from sklearn.utils.validation import check_is_fitted


VARIANTES = {
    "tokenizado_minimo": "Tokenización mínima; referencia sin limpieza editorial.",
    "combinado_stop_words": "Limpieza editorial, tokenización y eliminación de stop words.",
    "combinado_lemas": "Limpieza editorial y lematización con filtrado gramatical.",
    "tokenizado_lemas": "Limpieza editorial, tokenización previa y lematización.",
    "stopwords_lemas": "Limpieza editorial, tokenización, stop words y lematización.",
    "solo_stop_words": "Tokenización y stop words, sin limpieza editorial.",
    "solo_lematizado": "Lematización con filtrado gramatical, sin limpieza editorial.",
}
ORDENES_NGRAMAS = {
    "unigramas": (1,), "bigramas": (2,), "trigramas": (3,),
    "unigramas_bigramas": (1, 2), "unigramas_trigramas": (1, 3),
    "bigramas_trigramas": (2, 3), "unigramas_bigramas_trigramas": (1, 2, 3),
}
TOKEN = re.compile(r"(?u)\b\w\w+\b")
DOI = re.compile(r"(?i)(?:(?:https?://(?:dx\.)?doi\.org/)|(?:\bdoi\s*:\s*))?\b10\.\d{4,9}/[^\s<>\"\]]+")
ENCABEZADO = re.compile(
    r"(?i)\b(?:(?:Nature(?:\s+Communications)?|Scientific\s+Reports)\s*,\s*)?"
    r"Published\s+online\s*:\s*(?:\d{1,2}\s+[A-Za-z]+\s+\d{4}|\d{4}-\d{2}-\d{2})\s*;?"
)
EDITORIAL = re.compile(
    r"(?i)\bcontinue\s+reading\b\.{0,3}|\bread\s+more\b(?:\s+on\s+E360\b)?(?:\s*→)?"
    r"|\b(?:sign up|subscribe)(?: here| to)?[^.!?]*(?:[.!?]|$)"
    r"|\b(?:get our newsletter|delivered to your inbox)\b"
    r"|\bread the full (?:article|story)\b|\bsupport the guardian\b"
    r"|\bThe\s+post\s+[\s\S]{0,1200}?\s+appeared\s+first\s+on\s+"
    r"(?:Climate\s+Home\s+News|Carbon\s+Brief)\s*\.?\s*$"
    r"|\bThis\s+is\s+today['’]s\s+edition\s+of\s+The\s+Download,\s+our\s+weekday\s+newsletter\s+"
    r"that\s+provides\s+a\s+daily\s+dose\s+of\s+what['’]s\s+going\s+on\s+in\s+the\s+world\s+of\s+technology\."
    r"|\bThe\s+[^.!?\n]{0,80}\s+issue\s+of\s+the\s+Long\s+Read\s+magazine\s+is\s+out\s+now\."
    r"\s*Click\s+here\s+to\s+order\b"
)
URL = re.compile(r"https?://[^\s<>]+", re.I)
POS_DESCARTADOS = {"DET", "ADP", "CCONJ", "SCONJ", "PRON", "PART", "AUX", "PUNCT", "SPACE"}


# FUNCIÓN: limpiar_editorial
# Retira DOI, encabezados, enlaces y frases editoriales del texto; conserva información temática, entidades y números útiles.
def limpiar_editorial(texto):
    """Retira metadatos delimitados; conserva edades, COVID-19 y entidades temáticas."""
    texto = html.unescape(str(texto))
    texto = DOI.sub(" ", texto)
    texto = ENCABEZADO.sub(" ", texto)
    texto = URL.sub(" ", texto)
    texto = re.sub(r"<[^>]*>", " ", texto)
    texto = EDITORIAL.sub(" ", texto)
    texto = re.sub(r"[\x00-\x1f\x7f-\x9f]", " ", texto)
    return " ".join(texto.split())


# FUNCIÓN: identidad
# Devuelve las ocurrencias sin volver a tokenizarlas; conecta los n-gramas ya construidos con el vectorizador.
def identidad(ocurrencias):
    """El vectorizador recibe n-gramas completos, sin volver a separarlos."""
    return ocurrencias


# FUNCIÓN: cargar_spacy
# Carga y conserva en memoria el modelo inglés de spaCy para lematizar sin descargarlo ni recargarlo por documento.
@lru_cache(maxsize=1)
def cargar_spacy():
    import spacy
    return spacy.load("en_core_web_sm", disable=["parser", "ner"])


class NormalizacionEspecifica(TransformerMixin, BaseEstimator):
    """Genera tokens sin aprender estadísticas del corpus ni utilizar categorías."""

    # FUNCIÓN: __init__
    # Recibe el nombre de la variante y lo conserva como parámetro del transformador; aún no procesa documentos.
    def __init__(self, modo="stopwords_lemas"):
        self.modo = modo

    # FUNCIÓN: fit
    # Valida la variante y devuelve el transformador; no aprende vocabulario, IDF ni categorías del corpus.
    def fit(self, X, y=None):
        if self.modo not in VARIANTES:
            raise ValueError(f"Variante desconocida: {self.modo}")
        return self

    # FUNCIÓN: transform
    # Recibe textos y devuelve listas de tokens según la variante: limpieza editorial opcional, stop words y/o lematización.
    def transform(self, X):
        if self.modo not in VARIANTES:
            raise ValueError(f"Variante desconocida: {self.modo}")
        textos = [str(x) for x in X]
        if self.modo in {"combinado_stop_words", "combinado_lemas", "tokenizado_lemas", "stopwords_lemas"}:
            textos = [limpiar_editorial(x) for x in textos]
        if self.modo in {"tokenizado_minimo", "combinado_stop_words", "solo_stop_words"}:
            tokens = [TOKEN.findall(x.lower()) for x in textos]
            if self.modo != "tokenizado_minimo":
                tokens = [[t for t in fila if t not in ENGLISH_STOP_WORDS] for fila in tokens]
            return tokens
        if self.modo in {"tokenizado_lemas", "stopwords_lemas"}:
            tokens = [TOKEN.findall(x.lower()) for x in textos]
            if self.modo == "stopwords_lemas":
                tokens = [[t for t in fila if t not in ENGLISH_STOP_WORDS] for fila in tokens]
            textos = [" ".join(fila) for fila in tokens]
        resultado = []
        # LEMATIZACIÓN: spaCy convierte formas flexionadas a lemas; el filtrado gramatical depende de la variante.
        for doc in cargar_spacy().pipe(textos, batch_size=128):
            lemas = []
            for token in doc:
                if token.pos_ in POS_DESCARTADOS or token.is_punct or token.is_space:
                    continue
                lemas.extend(TOKEN.findall(token.lemma_.lower()))
            resultado.append(lemas)
        return resultado


class NgramasSeleccionados(TransformerMixin, BaseEstimator):
    """Admite también unigramas+trigramas, sin introducir bigramas."""

    # FUNCIÓN: __init__
    # Recibe los órdenes permitidos, por ejemplo (1,3), y los conserva; no genera bigramas si no se pidieron.
    def __init__(self, ordenes=(1,)):
        self.ordenes = ordenes

    # FUNCIÓN: fit
    # Devuelve el transformador sin aprender estadísticas del corpus; los órdenes están fijados desde su construcción.
    def fit(self, X, y=None):
        return self

    # FUNCIÓN: transform
    # Construye por documento secuencias contiguas de los órdenes solicitados y devuelve sus ocurrencias, sin vectorizar todavía.
    def transform(self, X):
        return [[" ".join(tokens[i:i+n]) for n in self.ordenes
                 for i in range(max(0, len(tokens)-n+1))] for tokens in X]


# FUNCIÓN: filas_validas
# Recibe una matriz y devuelve una máscara de vectores con norma no nula; evita asignar temas sin evidencia textual.
def filas_validas(X):
    """Un vector cero no contiene evidencia para una asignación temática."""
    norma2 = np.asarray(X.multiply(X).sum(axis=1)).ravel() if hasattr(X, "multiply") else np.sum(np.asarray(X)**2, axis=1)
    return norma2 > 1e-24


class KMeansDocumentosValidos(ClusterMixin, BaseEstimator):
    """Ajusta K-Means con filas no vacías; marca las demás con cluster_id=-1."""

    # FUNCIÓN: __init__
    # Configura número de grupos, semilla, reinicios y límite de iteraciones; la creación del objeto todavía no aprende centros.
    def __init__(self, n_clusters=6, random_state=0, n_init=10, max_iter=300):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.n_init = n_init
        self.max_iter = max_iter

    # FUNCIÓN: fit
    # Entrena centros solo con las filas no vacías de X; no utiliza y ni categorías y rechaza datos insuficientes para k grupos.
    def fit(self, X, y=None):
        mask = filas_validas(X)
        if mask.sum() < self.n_clusters:
            raise ValueError("No hay documentos representados suficientes para ajustar k centros.")
        # ENTRENAMIENTO NO SUPERVISADO: fit aprende centros con las filas válidas de X; y no se utiliza.
        # n_clusters es k; n_init repite inicializaciones; max_iter limita iteraciones; random_state fija la semilla.
        self.estimador_ = KMeans(n_clusters=self.n_clusters, init="k-means++", n_init=self.n_init,
                                 max_iter=self.max_iter, random_state=self.random_state).fit(X[mask])
        self.n_features_in_ = X.shape[1]
        return self

    # FUNCIÓN: predict
    # Asigna cada vector al centroide aprendido más cercano; devuelve -1 para vectores vacíos y no reajusta los centros.
    def predict(self, X):
        check_is_fitted(self, "estimador_")
        mask = filas_validas(X)
        # Los vectores sin contenido quedan en -1; no representan un tema ni un clúster adicional.
        labels = np.full(X.shape[0], -1, dtype=int)
        if mask.any():
            labels[mask] = self.estimador_.predict(X[mask])
        return labels

    # FUNCIÓN: cluster_centers_
    # Expone los centros del K-Means interno ya ajustado; comprueba antes que el modelo haya sido entrenado.
    @property
    def cluster_centers_(self):
        check_is_fitted(self, "estimador_")
        return self.estimador_.cluster_centers_


# Lectura de modelos históricos que apuntaban al módulo separado.
import sys
sys.modules.setdefault("normalizacion_especifica", sys.modules[__name__])
