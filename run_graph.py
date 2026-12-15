"""Analyse du graphe social (GraphFrames). Lancer run_etl.py (et run_ml.py) avant.

Usage :
    python run_graph.py
    python run_graph.py --lpa-iter 3        # moins d'itérations pour aller plus vite
Le jar GraphFrames est téléchargé depuis Maven Central au premier lancement.
"""
import argparse
import os

from pyspark.sql import functions as F

from sentistream.analytics.sql_analytics import ANALYTICS_DIR
from sentistream.common.paths import uri
from sentistream.common.spark_session import get_spark
from sentistream.graph import social_graph as sg
from sentistream.warehouse.build_star_schema import register_views


def save(df, name):
    df.coalesce(1).write.mode("overwrite").parquet(uri(os.path.join(ANALYTICS_DIR, name)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--lpa-iter", type=int, default=5)
    p.add_argument("--top", type=int, default=25)
    args = p.parse_args()

    spark = get_spark("SentiStream-Graph", {"spark.jars.packages": sg.GRAPHFRAMES_PACKAGE})
    spark.sparkContext.setCheckpointDir(uri(sg.CHECKPOINT_DIR))   # requis par connectedComponents
    try:
        register_views(spark)
        g = sg.build_graph(spark)

        print("\n=== Résumé du graphe ===")
        summary = sg.graph_summary(g)
        summary.show(truncate=False)
        save(summary, "graph_summary")

        print("=== Comptes les plus influents : PageRank vs citations ===")
        infl = sg.influence(g, args.top).cache()
        infl.show(args.top, truncate=False)
        save(infl, "graph_influence")

        print("=== Composantes connexes ===")
        comp = sg.components(g).cache()
        n_comp = comp.count()
        biggest = comp.filter("rang = 1").first()["taille"]
        n_vertices = g.vertices.count()
        print(f"{n_comp} composantes ; la plus grande regroupe {biggest} comptes "
              f"({biggest * 100 / n_vertices:.1f} % des {n_vertices} comptes du graphe)")
        comp.filter("rang <= 10").orderBy("rang").show()
        save(comp.filter("rang <= 100"), "graph_components")

        print("=== Communautés (propagation de labels) ===")
        comm = sg.communities(g, args.lpa_iter).cache()
        comm.show(truncate=60)
        save(comm, "graph_communities")

        print("=== Motif : comptes qui se mentionnent mutuellement ===")
        mutual = sg.mutual_mentions(g).cache()
        n_pairs = g.find("(a)-[]->(b); (b)-[]->(a)").filter("a.id < b.id").count()
        print(f"{n_pairs} paires de comptes en mention mutuelle ({n_pairs * 2 * 100 / g.edges.count():.1f} % des arêtes)")
        mutual.show(truncate=False)
        save(mutual, "graph_mutual_mentions")
        print(f"\nRésultats écrits dans {ANALYTICS_DIR}/graph_*")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
