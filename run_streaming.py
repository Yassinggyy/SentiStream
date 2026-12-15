"""Démonstration temps réel : producteur de tweets + Spark Structured Streaming.

Usage :
    python run_streaming.py                         # 5 min, producteur intégré, bad buzz à 2 min
    python run_streaming.py --duration 600 --rate 100
    python run_streaming.py --no-producer           # lancer le producteur à part :
        python -m sentistream.streaming.producer --rate 50
    python run_streaming.py --source kafka          # Kafka (broker sur localhost:9092)

Le modèle MLlib doit exister (python run_ml.py).
"""
import argparse
import os
import subprocess
import sys
import time

from pyspark.sql import functions as F

from sentistream.common.paths import uri
from sentistream.common.spark_session import get_spark
from sentistream.streaming import stream_job

KAFKA_PACKAGE = "org.apache.spark:spark-sql-kafka-0-10_2.13:{version}"


def ensure_topic(servers: str, topic: str = "tweets", partitions: int = 4):
    """Crée le topic Kafka s'il n'existe pas : Spark s'y abonne avant que le producteur n'écrive,
    et refuse de démarrer sur un topic inconnu (UnknownTopicOrPartitionException)."""
    from kafka.admin import KafkaAdminClient, NewTopic
    from kafka.errors import TopicAlreadyExistsError
    admin = KafkaAdminClient(bootstrap_servers=servers)
    try:
        admin.create_topics([NewTopic(topic, num_partitions=partitions, replication_factor=1)])
        print(f"[kafka] topic '{topic}' créé ({partitions} partitions)")
    except TopicAlreadyExistsError:
        pass
    finally:
        admin.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["file", "kafka"], default="file")
    p.add_argument("--duration", type=int, default=300, help="durée de la démo en secondes")
    p.add_argument("--rate", type=int, default=50, help="tweets par seconde du producteur")
    p.add_argument("--buzz-at", type=int, default=120, help="bad buzz simulé à N s (-1 = aucun)")
    p.add_argument("--buzz-seconds", type=int, default=90, help="durée du bad buzz")
    p.add_argument("--threshold", type=float, default=0.65, help="seuil d'alerte (part de négatifs)")
    p.add_argument("--no-producer", action="store_true")
    p.add_argument("--keep", action="store_true", help="ne pas effacer les sorties précédentes")
    p.add_argument("--kafka-servers", default="localhost:9092")
    args = p.parse_args()

    if not args.keep:
        stream_job.reset()

    extra = {"spark.sql.streaming.stateStore.providerClass":
             "org.apache.spark.sql.execution.streaming.state.RocksDBStateStoreProvider",
             "spark.sql.shuffle.partitions": "4"}
    if args.source == "kafka":
        ensure_topic(args.kafka_servers)
        import pyspark
        extra["spark.jars.packages"] = KAFKA_PACKAGE.format(version=pyspark.__version__)
    spark = get_spark("SentiStream-Streaming", extra)

    producer = None
    try:
        queries = stream_job.start(spark, args.source, args.threshold, kafka_servers=args.kafka_servers)
        print(f"[streaming] {len(queries)} requêtes démarrées : {[q.name for q in queries]}")

        if not args.no_producer:
            cmd = [sys.executable, "-u", "-m", "sentistream.streaming.producer",
                   "--sink", args.source, "--rate", str(args.rate), "--duration", str(args.duration),
                   "--buzz-at", str(args.buzz_at), "--buzz-seconds", str(args.buzz_seconds), "--kafka-servers", args.kafka_servers]
            producer = subprocess.Popen(cmd)

        t0 = time.time()
        while time.time() - t0 < args.duration:
            time.sleep(15)
            for q in queries:
                if q.exception():
                    raise q.exception()
            prog = queries[0].lastProgress
            if prog:
                print(f"[streaming {int(time.time() - t0)}s] lot {prog['batchId']} : "
                      f"{prog['numInputRows']} tweets, {prog.get('processedRowsPerSecond', 0):.0f} tweets/s traités")
        # arrêt propre : on laisse le producteur finir, puis chaque requête traite les
        # derniers fichiers avant d'être arrêtée (évite d'interrompre un lot en cours)
        if producer:
            producer.wait(timeout=60)
        print("[streaming] traitement des derniers lots...")
        for q in queries:
            q.processAllAvailable()
    finally:
        if producer and producer.poll() is None:
            producer.terminate()
        for q in spark.streams.active:
            q.stop()
        summary(spark)
        spark.stop()


def summary(spark):
    """Bilan de la démo à partir des sorties Parquet."""
    out = stream_job.OUTPUT_DIR
    print("\n=== Bilan du streaming ===")
    if os.path.exists(os.path.join(out, "scored_posts")):
        print("tweets traités :", spark.read.parquet(uri(os.path.join(out, "scored_posts"))).count())
    if os.path.exists(os.path.join(out, "sentiment_windows")):
        w = spark.read.parquet(uri(os.path.join(out, "sentiment_windows")))
        # mode update : une fenêtre est réécrite à chaque lot -> on garde sa dernière version
        (w.groupBy("window_start").agg(F.max_by(F.struct(*w.columns), "batch_id").alias("v"))
         .select("v.*").drop("batch_id").orderBy("window_start").show(30, truncate=False))
    if os.path.exists(os.path.join(out, "alerts")):
        print("fenêtres en alerte :")
        (spark.read.parquet(uri(os.path.join(out, "alerts")))
         .groupBy("window_start").agg(F.max("pct_negatif").alias("pct_negatif_max"),
                                      F.max("nb_posts").alias("nb_posts"))
         .orderBy("window_start").show())
    else:
        print("aucune alerte")


if __name__ == "__main__":
    main()
