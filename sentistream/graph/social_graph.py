"""Étape 6 : analyse du graphe social avec GraphFrames (API Python de GraphX).

Graphe orienté : sommet = compte, arête = A mentionne ou retweete B (pondérée par le nombre
d'interactions). Calculs :
  - degrés entrants / sortants ;
  - PageRank (influence) comparé au simple nombre de citations ;
  - composantes connexes (le graphe est-il un seul réseau ou des îlots ?) ;
  - communautés par propagation de labels (LPA) et opinion dominante de chacune ;
  - recherche de motifs : paires de comptes qui se mentionnent mutuellement.
"""
import os

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from sentistream.common.paths import DATA_DIR, uri

GRAPHFRAMES_PACKAGE = "io.graphframes:graphframes-spark4_2.13:0.12.3"
CHECKPOINT_DIR = os.path.join(DATA_DIR, "graph_checkpoints")


def build_graph(spark: SparkSession):
    from graphframes import GraphFrame  # import ici : le jar est chargé avec la session

    # une arête par paire (src, dst), tous types confondus, avec le détail mention / retweet
    edges = (spark.table("edge_interaction")
             .groupBy(F.col("src_user_id").alias("src"), F.col("dst_user_id").alias("dst"))
             .agg(F.sum("weight").alias("weight"),
                  F.sum(F.when(F.col("type") == "mention", F.col("weight")).otherwise(0)).alias("mentions"),
                  F.sum(F.when(F.col("type") == "retweet", F.col("weight")).otherwise(0)).alias("retweets"))
             .cache())

    # sentiment moyen exprimé par chaque compte (prédiction du modèle)
    user_sent = (spark.table("fact_post").groupBy("user_id")
                 .agg(F.count("*").alias("nb_posts"),
                      F.avg(F.coalesce("sentiment_pred", "sentiment_label")).alias("pct_positif")))

    # on ne garde que les comptes qui participent à au moins une interaction
    ids = edges.select(F.col("src").alias("id")).union(edges.select(F.col("dst").alias("id"))).distinct()
    vertices = (ids.join(spark.table("dim_user").withColumnRenamed("user_id", "id"), "id", "left")
                .join(user_sent.withColumnRenamed("user_id", "id"), "id", "left")
                .select("id", "username", "country", "followers",
                        F.coalesce("nb_posts", F.lit(0)).alias("nb_posts"), "pct_positif")
                .cache())
    return GraphFrame(vertices, edges)


def graph_summary(g) -> DataFrame:
    deg = g.inDegrees.join(g.outDegrees, "id", "full").fillna(0)
    stats = deg.agg(F.count("*").alias("nb_comptes"),
                    F.round(F.avg("inDegree"), 2).alias("degre_entrant_moyen"),
                    F.max("inDegree").alias("degre_entrant_max"),
                    F.max("outDegree").alias("degre_sortant_max"),
                    F.sum(F.when(F.col("inDegree") == 0, 1).otherwise(0)).alias("jamais_cites"))
    return stats.crossJoin(g.edges.agg(F.count("*").alias("nb_aretes"),
                                       F.sum("weight").alias("nb_interactions")))


def influence(g, top: int = 25) -> DataFrame:
    """PageRank vs nombre de citations : un compte cité par des comptes eux-mêmes influents
    gagne plus de PageRank qu'un compte cité autant de fois par des comptes isolés."""
    pr = g.pageRank(resetProbability=0.15, maxIter=10).vertices.select("id", "pagerank")
    cited = g.edges.groupBy(F.col("dst").alias("id")).agg(F.sum("weight").alias("citations"),
                                                         F.count("*").alias("comptes_distincts"))
    ranked = (g.vertices.join(pr, "id").join(cited, "id", "left").fillna(0, ["citations", "comptes_distincts"])
              .withColumn("rang_pagerank", F.row_number().over(Window.orderBy(F.desc("pagerank"))))
              .withColumn("rang_citations", F.row_number().over(Window.orderBy(F.desc("citations")))))
    return (ranked.filter(F.col("rang_pagerank") <= top)
            .select("rang_pagerank", "rang_citations", "username", F.round("pagerank", 2).alias("pagerank"),
                    "citations", "comptes_distincts", "nb_posts",
                    F.round(F.col("pct_positif") * 100, 1).alias("pct_positif"))
            .orderBy("rang_pagerank"))


def components(g) -> DataFrame:
    cc = g.connectedComponents()
    return (cc.groupBy("component").agg(F.count("*").alias("taille"))
            .withColumn("rang", F.row_number().over(Window.orderBy(F.desc("taille")))))


def communities(g, max_iter: int = 5, min_size: int = 50, top: int = 15) -> DataFrame:
    """Communautés par propagation de labels, avec opinion dominante et membres les plus cités."""
    lpa = g.labelPropagation(maxIter=max_iter)
    cited = g.edges.groupBy(F.col("dst").alias("id")).agg(F.sum("weight").alias("citations"))
    members = lpa.join(cited, "id", "left").fillna(0, ["citations"])
    leaders = (members.withColumn("r", F.row_number().over(Window.partitionBy("label").orderBy(F.desc("citations"))))
               .filter("r <= 3").groupBy("label")
               .agg(F.concat_ws(", ", F.collect_list("username")).alias("comptes_centraux")))
    return (members.groupBy("label")
            .agg(F.count("*").alias("taille"),
                 F.sum("nb_posts").alias("nb_posts"),
                 F.round(F.avg("pct_positif") * 100, 1).alias("pct_positif_moyen"))
            .filter(F.col("taille") >= min_size)
            .join(leaders, "label")
            .withColumn("opinion", F.when(F.col("pct_positif_moyen") >= 60, "positive")
                        .when(F.col("pct_positif_moyen") <= 45, "négative").otherwise("partagée"))
            .orderBy(F.desc("taille")).limit(top))


def mutual_mentions(g, top: int = 15) -> DataFrame:
    """Motif GraphFrames : (a)-[]->(b) et (b)-[]->(a)."""
    m = g.find("(a)-[e1]->(b); (b)-[e2]->(a)").filter("a.id < b.id")
    return (m.select(F.col("a.username").alias("compte_a"), F.col("b.username").alias("compte_b"),
                     F.col("e1.weight").alias("a_vers_b"), F.col("e2.weight").alias("b_vers_a"))
            .withColumn("total", F.col("a_vers_b") + F.col("b_vers_a"))
            .orderBy(F.desc("total")).limit(top))
