"""Étape 1 : ingestion et nettoyage des publications (DataFrames + RDD).

Entrée  : data/raw/tweets.csv (format Sentiment140, + likes/retweets optionnels)
Sortie  : data/clean/posts (Parquet partitionné par date)
"""
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, LongType, StringType, StructField, StructType

from sentistream.common.paths import CLEAN_DIR, RAW_DIR, uri
import os

RAW_SCHEMA = StructType([
    StructField("target", IntegerType()),
    StructField("post_id", LongType()),
    StructField("date_raw", StringType()),
    StructField("query_flag", StringType()),
    StructField("user", StringType()),
    StructField("text", StringType()),
    StructField("likes", IntegerType()),      # absents dans le vrai Sentiment140 -> null -> 0
    StructField("retweets", IntegerType()),
])

URL_RE = r"(https?://\S+|www\.\S+)"
MENTION_RE = r"@(\w+)"
HASHTAG_RE = r"#(\w+)"


def read_raw(spark: SparkSession, path: str = None, encoding: str = "UTF-8") -> DataFrame:
    """Lit le CSV brut avec un schéma explicite (pas d'inférence : plus rapide et sûr)."""
    path = path or os.path.join(RAW_DIR, "tweets.csv")
    return (spark.read
            .option("header", "false")
            .option("encoding", encoding)          # "ISO-8859-1" pour le vrai Sentiment140
            .option("mode", "PERMISSIVE")
            .schema(RAW_SCHEMA)
            .csv(uri(path)))


def clean(df: DataFrame, dedupe: bool = True) -> DataFrame:
    """Nettoyage + enrichissement, entièrement en fonctions Spark natives (pas d'UDF Python).
    dedupe=False en streaming : le dédoublonnage s'y fait avec un watermark (état borné)."""
    # "Mon Nov 16 10:19:42 UTC 2026" -> on retire le jour de la semaine et le fuseau
    # (le parseur de Spark 3+/4 ne sait pas lire "EEE").
    date_core = F.concat_ws(" ",
                            F.split("date_raw", " ").getItem(1),
                            F.split("date_raw", " ").getItem(2),
                            F.split("date_raw", " ").getItem(3),
                            F.split("date_raw", " ").getItem(5))

    lower = F.lower(F.col("text"))
    text_clean = lower
    text_clean = F.regexp_replace(text_clean, r"^rt\s+@\w+:?", " ")        # préfixe de retweet
    text_clean = F.regexp_replace(text_clean, URL_RE, " ")
    text_clean = F.regexp_replace(text_clean, MENTION_RE, " ")
    text_clean = F.regexp_replace(text_clean, r"&\w+;", " ")                # entités HTML (&amp;)
    text_clean = F.regexp_replace(text_clean, r"[^a-z0-9#'\s]", " ")       # emojis, ponctuation
    text_clean = F.trim(F.regexp_replace(text_clean, r"\s+", " "))

    # on filtre les textes vides AVANT de dédoublonner, pour ne pas garder une copie vide
    df = (df.filter(F.col("post_id").isNotNull())
          .filter(F.col("text").isNotNull() & (F.length(F.trim("text")) > 0)))
    if dedupe:
        df = df.dropDuplicates(["post_id"])
    return (df
            .withColumn("created_at", F.to_timestamp(date_core, "MMM dd HH:mm:ss yyyy"))
            .filter(F.col("created_at").isNotNull())
            .withColumn("date", F.to_date("created_at"))
            .withColumn("sentiment", F.when(F.col("target") == 4, 1).when(F.col("target") == 0, 0))
            .withColumn("text_clean", text_clean)
            .withColumn("hashtags", F.array_distinct(F.regexp_extract_all(lower, F.lit(HASHTAG_RE), 1)))
            # les noms d'utilisateur Twitter ne sont pas sensibles à la casse -> minuscules partout
            .withColumn("user", F.lower(F.trim("user")))
            .withColumn("mentions", F.array_distinct(F.regexp_extract_all(lower, F.lit(MENTION_RE), 1)))
            .withColumn("is_retweet", lower.rlike(r"^rt\s+@"))
            .withColumn("retweet_of", F.when(F.col("is_retweet"),
                                             F.regexp_extract(lower, r"^rt\s+@(\w+)", 1)))
            .withColumn("likes", F.coalesce("likes", F.lit(0)))
            .withColumn("retweets", F.coalesce("retweets", F.lit(0)))
            .withColumn("n_words", F.size(F.split("text_clean", " ")))
            .filter(F.length("text_clean") > 0)
            .select("post_id", "user", "created_at", "date", "text", "text_clean", "sentiment",
                    "hashtags", "mentions", "is_retweet", "retweet_of", "likes", "retweets", "n_words"))


def rdd_stats(posts: DataFrame, top: int = 10):
    """Démonstration RDD : comptages de hashtags et d'interactions avec map/flatMap/reduceByKey."""
    rdd = posts.select("user", "hashtags", "mentions").rdd

    hashtag_counts = (rdd.flatMap(lambda r: r.hashtags or [])
                      .map(lambda h: (h, 1))
                      .reduceByKey(lambda a, b: a + b)
                      .sortBy(lambda kv: -kv[1]))

    mention_edges = (rdd.flatMap(lambda r: [((r.user, m), 1) for m in (r.mentions or []) if m != r.user])
                     .reduceByKey(lambda a, b: a + b))

    most_mentioned = (mention_edges.map(lambda kv: (kv[0][1], kv[1]))
                      .reduceByKey(lambda a, b: a + b)
                      .takeOrdered(top, key=lambda kv: -kv[1]))

    return {
        "top_hashtags": hashtag_counts.take(top),
        "n_distinct_hashtags": hashtag_counts.count(),
        "n_mention_edges": mention_edges.count(),
        "most_mentioned": most_mentioned,
    }


def run(spark: SparkSession, raw_path: str = None, encoding: str = "UTF-8") -> DataFrame:
    raw = read_raw(spark, raw_path, encoding)
    n_raw = raw.count()
    posts = clean(raw).cache()
    n_clean = posts.count()

    print(f"[ingestion] lignes brutes : {n_raw} | après nettoyage : {n_clean} | rejetées : {n_raw - n_clean}")
    posts.groupBy("sentiment").count().orderBy("sentiment").show()

    stats = rdd_stats(posts)
    print(f"[RDD] hashtags distincts : {stats['n_distinct_hashtags']} | arêtes de mention : {stats['n_mention_edges']}")
    print("[RDD] top hashtags :", stats["top_hashtags"])
    print("[RDD] utilisateurs les plus mentionnés :", stats["most_mentioned"])

    (posts.write.mode("overwrite")
     .partitionBy("date")
     .parquet(uri(os.path.join(CLEAN_DIR, "posts"))))
    print(f"[ingestion] écrit dans {os.path.join(CLEAN_DIR, 'posts')}")
    return posts
