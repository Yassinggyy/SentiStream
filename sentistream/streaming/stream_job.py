"""Étape 5 : traitement temps réel avec Spark Structured Streaming.

Source : fichiers JSON déposés par le producteur (data/stream/input) ou topic Kafka.
Pour chaque micro-lot (toutes les 10 s) :
  1. même nettoyage que le batch (ingest_clean.clean) + dédoublonnage avec watermark ;
  2. prédiction du sentiment à la volée avec le modèle MLlib sauvegardé ;
  3. trois requêtes en parallèle :
     - scored_posts      : chaque tweet avec sa prédiction (Parquet, mode append) ;
     - sentiment_windows : fenêtres d'1 minute (volume, % négatif, précision en direct)
                           + ALERTES « bad buzz » quand le % négatif dépasse un seuil ;
     - hashtag_trends    : hashtags par fenêtre glissante de 10 min (pas d'1 min).
Sorties : data/stream/output/<requête>, points de reprise dans data/stream/checkpoints/.
"""
import os
import shutil

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from sentistream.common.paths import DATA_DIR, uri
from sentistream.ingestion.ingest_clean import RAW_SCHEMA, clean
from sentistream.ml import sentiment_model as sm

STREAM_DIR = os.path.join(DATA_DIR, "stream")
INPUT_DIR = os.path.join(STREAM_DIR, "input")
OUTPUT_DIR = os.path.join(STREAM_DIR, "output")
CHECKPOINT_DIR = os.path.join(STREAM_DIR, "checkpoints")

WATERMARK = "2 minutes"          # retard toléré pour un tweet
TRIGGER = "10 seconds"           # fréquence des micro-lots


def _out(name: str) -> str:
    return uri(os.path.join(OUTPUT_DIR, name))


def _chk(name: str) -> str:
    return uri(os.path.join(CHECKPOINT_DIR, name))


def reset() -> None:
    """Repart de zéro : vide les entrées, sorties et points de reprise du streaming."""
    for d in (INPUT_DIR, OUTPUT_DIR, CHECKPOINT_DIR):
        shutil.rmtree(d, ignore_errors=True)
    os.makedirs(INPUT_DIR, exist_ok=True)


def read_source(spark: SparkSession, source: str, kafka_servers: str, topic: str) -> DataFrame:
    if source == "kafka":
        # nécessite le connecteur spark-sql-kafka (voir run_streaming.py --source kafka)
        raw = (spark.readStream.format("kafka")
               .option("kafka.bootstrap.servers", kafka_servers)
               .option("subscribe", topic)
               .option("startingOffsets", "latest")
               .load())
        return (raw.select(F.from_json(F.col("value").cast("string"), RAW_SCHEMA).alias("m"))
                .select("m.*"))
    return (spark.readStream
            .schema(RAW_SCHEMA)               # obligatoire en streaming : pas d'inférence
            .option("maxFilesPerTrigger", 20)
            .json(uri(INPUT_DIR)))


def scored_stream(spark: SparkSession, source: str = "file", kafka_servers: str = "localhost:9092",
                  topic: str = "tweets") -> DataFrame:
    posts = (clean(read_source(spark, source, kafka_servers, topic), dedupe=False)
             .withWatermark("created_at", WATERMARK)
             .dropDuplicatesWithinWatermark(["post_id"]))
    model = sm.load_model()
    return (sm.score(model, posts)
            .select("post_id", "user", "created_at", "text", "text_clean", "hashtags", "mentions",
                    "likes", "retweets",
                    F.col("sentiment").alias("sentiment_label"),   # vrai label, connu ici car rejoué
                    "sentiment_pred", "sentiment_score"))


def _alert_writer(neg_threshold: float, min_posts: int):
    """foreachBatch : sauvegarde les agrégats de fenêtre et lève les alertes « bad buzz ».
    En mode update, une fenêtre revient à chaque lot : on n'affiche son alerte qu'une fois,
    mais chaque mise à jour est enregistrée."""
    already_alerted = set()

    def write(batch: DataFrame, batch_id: int):
        batch = batch.withColumn("batch_id", F.lit(batch_id)).cache()
        if batch.isEmpty():
            batch.unpersist()
            return
        batch.write.mode("append").parquet(_out("sentiment_windows"))
        alerts = (batch.filter((F.col("pct_negatif") >= neg_threshold * 100) & (F.col("nb_posts") >= min_posts))
                  # heures formatées par Spark : même fuseau que les tables (UTC)
                  .withColumn("debut", F.date_format("window_start", "HH:mm"))
                  .withColumn("fin", F.date_format("window_end", "HH:mm")))
        rows = alerts.collect()
        for r in rows:
            if r["debut"] not in already_alerted:
                already_alerted.add(r["debut"])
                print(f"\n*** ALERTE BAD BUZZ *** fenêtre {r['debut']}-{r['fin']} UTC : "
                      f"{r['pct_negatif']}% de messages négatifs sur {r['nb_posts']} tweets")
        if rows:
            (alerts.drop("debut", "fin").withColumn("detected_at", F.current_timestamp())
             .write.mode("append").parquet(_out("alerts")))
        batch.unpersist()
    return write


def _trend_writer(top: int):
    def write(batch: DataFrame, batch_id: int):
        if batch.isEmpty():
            return
        (batch.withColumn("batch_id", F.lit(batch_id))
         .write.mode("append").parquet(_out("hashtag_trends")))
        # fenêtre « courante » = les 10 dernières minutes : celle qui commence 9 min avant la
        # plus récente (les fenêtres glissantes plus tardives ne contiennent que la fin du flux)
        last_start = batch.agg(F.max("window_start").alias("m")).first()["m"]
        top_rows = (batch.filter(F.col("window_start") == F.lit(last_start) - F.expr("INTERVAL 9 MINUTES"))
                    .withColumn("fin", F.date_format("window_end", "HH:mm"))
                    .orderBy(F.desc("nb_posts")).limit(top).collect())
        if top_rows:
            print(f"[tendances jusqu'à {top_rows[0]['fin']} UTC] "
                  + ", ".join(f"#{r['hashtag']} ({r['nb_posts']})" for r in top_rows))
    return write


def start(spark: SparkSession, source: str = "file", neg_threshold: float = 0.65, min_posts: int = 100,
          kafka_servers: str = "localhost:9092", topic: str = "tweets"):
    scored = scored_stream(spark, source, kafka_servers, topic)
    queries = []

    # 1. tous les tweets notés (append : chaque tweet est écrit une seule fois)
    queries.append(scored.writeStream.queryName("scored_posts")
                   .format("parquet").outputMode("append")
                   .option("path", _out("scored_posts"))
                   .option("checkpointLocation", _chk("scored_posts"))
                   .trigger(processingTime=TRIGGER).start())

    # 2. sentiment par fenêtre d'1 minute + alertes (update : résultats provisoires à chaque lot)
    windows = (scored.groupBy(F.window("created_at", "1 minute"))
               .agg(F.count("*").alias("nb_posts"),
                    F.round((1 - F.avg("sentiment_pred")) * 100, 1).alias("pct_negatif"),
                    F.round(F.avg("sentiment_score"), 3).alias("score_moyen"),
                    F.round(F.avg((F.col("sentiment_pred") == F.col("sentiment_label")).cast("int")) * 100, 1)
                    .alias("precision_live"))
               .select(F.col("window.start").alias("window_start"), F.col("window.end").alias("window_end"),
                       "nb_posts", "pct_negatif", "score_moyen", "precision_live"))
    queries.append(windows.writeStream.queryName("sentiment_windows")
                   .outputMode("update")
                   .foreachBatch(_alert_writer(neg_threshold, min_posts))
                   .option("checkpointLocation", _chk("sentiment_windows"))
                   .trigger(processingTime=TRIGGER).start())

    # 3. hashtags tendance sur fenêtre glissante de 10 min, mise à jour chaque minute
    trends = (scored.select("created_at", F.explode("hashtags").alias("hashtag"))
              .groupBy(F.window("created_at", "10 minutes", "1 minute"), "hashtag")
              .agg(F.count("*").alias("nb_posts"))
              .select(F.col("window.start").alias("window_start"), F.col("window.end").alias("window_end"),
                      "hashtag", "nb_posts"))
    queries.append(trends.writeStream.queryName("hashtag_trends")
                   .outputMode("update")
                   .foreachBatch(_trend_writer(5))
                   .option("checkpointLocation", _chk("hashtag_trends"))
                   .trigger(processingTime=TRIGGER).start())
    return queries
