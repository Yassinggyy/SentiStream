"""Étape 2 : construction de l'entrepôt en schéma en étoile (Parquet) + vues Spark SQL.

Entrée  : data/clean/posts, data/raw/users.csv
Sortie  : data/warehouse/{fact_post, dim_user, dim_time, dim_hashtag,
                          bridge_post_hashtag, edge_interaction}
"""
import os

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from sentistream.common.paths import CLEAN_DIR, RAW_DIR, WAREHOUSE_DIR, uri

TABLES = ["fact_post", "dim_user", "dim_time", "dim_hashtag", "bridge_post_hashtag", "edge_interaction"]

# Thème de chaque hashtag connu (les autres -> "other"). Enrichi plus tard par la détection de thèmes (LDA).
HASHTAG_THEMES = {
    "tech": ["iphone", "android", "ai", "chatgpt", "windows"],
    "sport": ["football", "wydad", "raja", "championsleague", "botola"],
    "entertainment": ["netflix", "music", "cinema", "gaming"],
    "travel": ["ramadan", "marrakech", "travel", "ryanair"],
    "telecom": ["maroctelecom", "orange", "inwi", "5g"],
}


def _path(name: str) -> str:
    return uri(os.path.join(WAREHOUSE_DIR, name))


def build_dim_time(posts: DataFrame) -> DataFrame:
    hour = F.date_trunc("hour", "created_at")
    return (posts.select(hour.alias("hour_ts")).distinct()
            .withColumn("time_id", F.date_format("hour_ts", "yyyyMMddHH").cast("long"))
            .withColumn("date", F.to_date("hour_ts"))
            .withColumn("hour", F.hour("hour_ts"))
            .withColumn("day_of_week", F.dayofweek("hour_ts"))          # 1 = dimanche
            .withColumn("day_name", F.date_format("hour_ts", "EEEE"))
            .withColumn("week", F.weekofyear("hour_ts"))
            .withColumn("month", F.month("hour_ts"))
            .withColumn("year", F.year("hour_ts"))
            .withColumn("is_weekend", F.col("day_of_week").isin(1, 7)))


def build_dim_user(spark: SparkSession, posts: DataFrame, users_csv: str = None) -> DataFrame:
    """Tous les comptes vus (auteurs + mentionnés), enrichis par users.csv s'il existe."""
    authors = posts.select(F.col("user").alias("username"))
    mentioned = posts.select(F.explode("mentions").alias("username"))
    all_users = authors.union(mentioned).distinct()

    users_csv = users_csv or os.path.join(RAW_DIR, "users.csv")
    if os.path.exists(users_csv):
        profiles = (spark.read.option("header", "true").option("inferSchema", "true").csv(uri(users_csv))
                    .withColumnRenamed("user", "username"))
        all_users = all_users.join(profiles, "username", "left")
    else:
        all_users = (all_users.withColumn("country", F.lit(None).cast("string"))
                     .withColumn("followers", F.lit(None).cast("int"))
                     .withColumn("signup_date", F.lit(None).cast("date")))

    return all_users.withColumn("user_id", F.dense_rank().over(Window.orderBy("username")).cast("long")) \
        .select("user_id", "username", "country", "followers", "signup_date")


def build_dim_hashtag(spark: SparkSession, posts: DataFrame) -> DataFrame:
    themes = spark.createDataFrame([(h, t) for t, hs in HASHTAG_THEMES.items() for h in hs], ["hashtag", "theme"])
    return (posts.select(F.explode("hashtags").alias("hashtag")).distinct()
            .join(F.broadcast(themes), "hashtag", "left")
            .fillna({"theme": "other"})
            .withColumn("hashtag_id", F.dense_rank().over(Window.orderBy("hashtag")).cast("long"))
            .select("hashtag_id", "hashtag", "theme"))


def build_fact_post(posts: DataFrame, dim_user: DataFrame) -> DataFrame:
    users = dim_user.select("user_id", F.col("username").alias("user"))
    return (posts.join(users, "user")
            .withColumn("time_id", F.date_format(F.date_trunc("hour", "created_at"), "yyyyMMddHH").cast("long"))
            .withColumn("source", F.lit("twitter"))
            .withColumn("sentiment_pred", F.lit(None).cast("int"))      # rempli par le modèle MLlib
            .withColumn("sentiment_score", F.lit(None).cast("double"))
            .select("post_id", "user_id", "time_id", "created_at", "date", "source", "text_clean",
                    F.col("sentiment").alias("sentiment_label"), "sentiment_pred", "sentiment_score",
                    "likes", "retweets", "is_retweet", "n_words"))


def build_bridge(posts: DataFrame, dim_hashtag: DataFrame) -> DataFrame:
    return (posts.select("post_id", F.explode("hashtags").alias("hashtag"))
            .join(F.broadcast(dim_hashtag), "hashtag")
            .select("post_id", "hashtag_id"))


def build_edges(posts: DataFrame, dim_user: DataFrame) -> DataFrame:
    """Arêtes du graphe social : auteur -> compte mentionné / retweeté, pondérées par le nombre d'interactions."""
    inter = (posts.select("user", "retweet_of", F.explode("mentions").alias("target"))
             .filter(F.col("target") != F.col("user"))
             .withColumn("type", F.when(F.col("target") == F.col("retweet_of"), "retweet").otherwise("mention"))
             .groupBy("user", "target", "type").agg(F.count("*").alias("weight")))
    ids = dim_user.select("user_id", "username")
    return (inter
            .join(ids.withColumnRenamed("user_id", "src_user_id"), inter.user == F.col("username"))
            .drop("username")
            .join(ids.withColumnRenamed("user_id", "dst_user_id"), inter.target == F.col("username"))
            .select("src_user_id", "dst_user_id", "type", "weight"))


def register_views(spark: SparkSession) -> None:
    """Expose les tables Parquet de l'entrepôt comme vues Spark SQL."""
    for t in TABLES:
        spark.read.parquet(_path(t)).createOrReplaceTempView(t)


def run(spark: SparkSession, users_csv: str = None) -> None:
    posts = spark.read.parquet(uri(os.path.join(CLEAN_DIR, "posts"))).cache()

    dim_time = build_dim_time(posts)
    dim_user = build_dim_user(spark, posts, users_csv).cache()
    dim_hashtag = build_dim_hashtag(spark, posts).cache()
    fact = build_fact_post(posts, dim_user)
    bridge = build_bridge(posts, dim_hashtag)
    edges = build_edges(posts, dim_user)

    dim_time.write.mode("overwrite").parquet(_path("dim_time"))
    dim_user.write.mode("overwrite").parquet(_path("dim_user"))
    dim_hashtag.write.mode("overwrite").parquet(_path("dim_hashtag"))
    fact.write.mode("overwrite").partitionBy("date").parquet(_path("fact_post"))
    bridge.write.mode("overwrite").parquet(_path("bridge_post_hashtag"))
    edges.write.mode("overwrite").parquet(_path("edge_interaction"))

    register_views(spark)
    print("[entrepôt] tables écrites dans", WAREHOUSE_DIR)
    for t in TABLES:
        print(f"  {t:<22} {spark.table(t).count():>8} lignes")

    print("\n[contrôle SQL] sentiment par thème :")
    spark.sql("""
        SELECT h.theme,
               COUNT(DISTINCT f.post_id)                         AS nb_posts,
               ROUND(AVG(f.sentiment_label) * 100, 1)            AS pct_positif
        FROM fact_post f
        JOIN bridge_post_hashtag b ON f.post_id = b.post_id
        JOIN dim_hashtag h         ON b.hashtag_id = h.hashtag_id
        GROUP BY h.theme
        ORDER BY nb_posts DESC
    """).show()
