"""Consulta salidas publicadas o una corrida concreta de K-Means, sin entrenar."""
import argparse
import json
from pathlib import Path
import pandas as pd

RESULTADOS_DIR = Path(__file__).resolve().parents[1] / "resultados"


# FUNCIÓN: load_required_tsv
# Recibe una ruta, comprueba que exista y devuelve la tabla TSV; informa un error claro si falta la salida.
def load_required_tsv(path):
    path=Path(path)
    if not path.is_file(): raise FileNotFoundError(f"No existe la tabla: {path}")
    return pd.read_csv(path,sep="\t")


# FUNCIÓN: carpeta
# Elige la corrida solicitada mediante argumentos o los resultados oficiales; devuelve la ruta que consultará el inspector.
def carpeta(args):
    return args.run_dir if args.run_dir else RESULTADOS_DIR


# FUNCIÓN: show_experiments
# Carga el registro de pruebas, aplica los filtros solicitados y muestra configuraciones y métricas; no realiza ajustes.
def show_experiments(args):
    df=load_required_tsv(carpeta(args)/"01_experimentacion"/"clustering_experiments.tsv")
    for arg,col in (("experiment_id","experiment_id"),("normalization","normalization"),("representation","representation"),("method","method")):
        val=getattr(args,arg)
        if val: df=df[df[col].astype(str).str.contains(val,case=False,na=False,regex=False)]
    if args.eligible_only: df=df[df["eligible"].astype(str).str.lower().eq("true")]
    df=df.sort_values("silhouette",ascending=False,na_position="last")
    cols=[c for c in ("experiment_id","normalization","representation","method","k","silhouette","coverage_dev","largest_cluster_share","stability_ari","eligible","status","rejection_reason","selected") if c in df]
    print(df[cols].head(args.limit).to_string(index=False) if not df.empty else "No hay coincidencias.")


# FUNCIÓN: show_selected
# Busca selected=yes y exige un único ganador de clustering; muestra su configuración y métricas.
def show_selected(args):
    df=load_required_tsv(carpeta(args)/"01_experimentacion"/"clustering_experiments.tsv")
    selected=df[df.selected.astype(str).str.lower().eq("yes")]
    if len(selected)!=1: raise ValueError(f"Se esperaba un ganador y aparecen {len(selected)}. Revisa la corrida.")
    print(selected.iloc[0].to_string())


# FUNCIÓN: show_cluster
# Muestra tamaños, términos y representantes de uno o de todos los grupos a partir de las tablas ya guardadas.
def show_cluster(args):
    df=load_required_tsv(carpeta(args)/"03_interpretacion"/"cluster_interpretation.tsv")
    if args.cluster_id is not None: df=df[df.cluster_id==args.cluster_id]
    print(df.sort_values("cluster_id").to_string(index=False) if not df.empty else "No existe ese grupo.")


# FUNCIÓN: show_assignments
# Filtra asignaciones por grupo y partición, limita las filas mostradas y aclara que -1 significa sin representación.
def show_assignments(args):
    df=load_required_tsv(carpeta(args)/"02_asignaciones"/"clustering_results.tsv")
    if args.cluster_id is not None: df=df[df.cluster_id==args.cluster_id]
    if args.split: df=df[df.split==args.split]
    print(df.head(args.limit).to_string(index=False))
    print(f"Mostradas {min(args.limit,len(df))} de {len(df)} coincidencias. Grupo -1: sin representación.")


# FUNCIÓN: show_summary
# Lee el manifiesto y las métricas publicadas; muestra estado, cantidad de documentos y resultados por partición.
def show_summary(args):
    base=carpeta(args)
    path=base/("manifest.json" if args.run_dir else "run_manifest.json")
    if not path.exists(): raise FileNotFoundError("Esta salida es histórica o no tiene manifiesto de la corrección.")
    data=json.loads(path.read_text(encoding="utf-8"))
    print(json.dumps({k:data[k] for k in ("run_id","estado","documentos","particiones","configuraciones_previstas","configuraciones_registradas","evaluadas") if k in data},ensure_ascii=False,indent=2))
    metrics=base/"03_interpretacion"/"clustering_metrics.tsv"
    if metrics.exists(): print(load_required_tsv(metrics).to_string(index=False))


# FUNCIÓN: show_k_analysis
# Lee el resumen y la curva del codo; muestra k, inercia, Silhouette, concentración y admisibilidad sin entrenar.
def show_k_analysis(args):
    base=carpeta(args)/"04_analisis_k"
    print((base/"resumen_analisis_k.json").read_text(encoding="utf-8"))
    frame=load_required_tsv(base/"analisis_k.tsv")
    print(frame[["k","inertia_train","silhouette_dev","largest_train_share","largest_dev_share","eligible"]].to_string(index=False))


# FUNCIÓN: build_parser
# Define argumentos de terminal, valores predeterminados y opciones permitidas; devuelve el analizador sin entrenar.
def build_parser():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,help="Corrida concreta; por defecto consulta la publicación final.")
    subs=parser.add_subparsers(dest="command",required=True)
    experiments=subs.add_parser("experiments")
    for name in ("experiment-id","normalization","representation","method"): experiments.add_argument("--"+name)
    experiments.add_argument("--limit",type=int,default=20)
    experiments.add_argument("--eligible-only",action="store_true")
    experiments.set_defaults(handler=show_experiments)
    subs.add_parser("selected").set_defaults(handler=show_selected)
    cluster=subs.add_parser("cluster");cluster.add_argument("--cluster-id",type=int);cluster.set_defaults(handler=show_cluster)
    assignments=subs.add_parser("assignments");assignments.add_argument("--cluster-id",type=int)
    assignments.add_argument("--split",choices=("train","dev","test"));assignments.add_argument("--limit",type=int,default=20)
    assignments.set_defaults(handler=show_assignments)
    subs.add_parser("summary").set_defaults(handler=show_summary)
    subs.add_parser("analysis-k").set_defaults(handler=show_k_analysis)
    return parser


if __name__=="__main__":
    parser=build_parser();args=parser.parse_args()
    if hasattr(args,"limit") and args.limit<1: parser.error("limit debe ser positivo")
    try: args.handler(args)
    except (ValueError,FileNotFoundError) as error: parser.exit(2,str(error)+"\n")
