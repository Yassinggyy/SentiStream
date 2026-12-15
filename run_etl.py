"""Pipeline batch SentiStream : ingestion/nettoyage puis entrepôt en étoile.

Usage :
    python run_etl.py --dataset sentiment140     # vrai jeu Stanford (après scripts/prepare_sentiment140.py)
    python run_etl.py --dataset sample           # jeu synthétique (après scripts/generate_sample_data.py)
    python run_etl.py --raw fichier.csv --users profils.csv --encoding ISO-8859-1
"""
import argparse
import os
import time

from sentistream.common.paths import RAW_DIR
from sentistream.common.spark_session import get_spark
from sentistream.ingestion import ingest_clean
from sentistream.warehouse import build_star_schema

DATASETS = {
    "sentiment140": (os.path.join(RAW_DIR, "sentiment140", "tweets.csv"),
                     os.path.join(RAW_DIR, "sentiment140", "users.csv")),
    "sample": (os.path.join(RAW_DIR, "tweets.csv"), os.path.join(RAW_DIR, "users.csv")),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=list(DATASETS), default="sentiment140")
    p.add_argument("--raw", help="CSV brut (remplace celui du --dataset)")
    p.add_argument("--users", help="CSV des profils utilisateurs (remplace celui du --dataset)")
    p.add_argument("--encoding", default="UTF-8")
    args = p.parse_args()
    raw, users = DATASETS[args.dataset]
    raw, users = args.raw or raw, args.users or users

    spark = get_spark("SentiStream-ETL")
    t0 = time.time()
    try:
        ingest_clean.run(spark, raw, args.encoding)
        build_star_schema.run(spark, users)
    finally:
        spark.stop()
    print(f"Pipeline terminé en {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
