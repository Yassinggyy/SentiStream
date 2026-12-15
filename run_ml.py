"""Machine Learning (MLlib) : modèle de sentiment, prédiction sur l'entrepôt, détection de thèmes.

Usage :
    python run_ml.py                 # tout
    python run_ml.py --skip-topics   # seulement le modèle de sentiment
"""
import argparse
import os
import shutil

from pyspark.sql import functions as F

from sentistream.common.paths import WAREHOUSE_DIR, uri
from sentistream.common.spark_session import get_spark
from sentistream.analytics.sql_analytics import ANALYTICS_DIR
from sentistream.ml import sentiment_model as sm
from sentistream.ml import topics
from sentistream.warehouse.build_star_schema import register_views


def update_fact_post(spark, model):
    """Remplit sentiment_pred / sentiment_score dans fact_post.
    On écrit dans un dossier temporaire puis on remplace : Spark ne peut pas écraser
    un Parquet qu'il est en train de lire."""
    fact = spark.table("fact_post")
    scored = sm.score(model, fact.drop("sentiment_pred", "sentiment_score"))
    scored = scored.select(*fact.columns)
    tmp = os.path.join(WAREHOUSE_DIR, "fact_post__tmp")
    scored.write.mode("overwrite").partitionBy("date").parquet(uri(tmp))

    final = os.path.join(WAREHOUSE_DIR, "fact_post")
    shutil.rmtree(final)
    os.rename(tmp, final)
    register_views(spark)
    print("[MLlib] fact_post mis à jour avec sentiment_pred et sentiment_score")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--skip-topics", action="store_true")
    p.add_argument("--k", type=int, default=8, help="nombre de thèmes LDA")
    p.add_argument("--sample", type=int, default=200000,
                   help="tweets utilisés pour entraîner/tester (0 = tous)")
    p.add_argument("--lda-sample", type=int, default=200000, help="tweets utilisés par LDA")
    args = p.parse_args()

    spark = get_spark("SentiStream-MLlib")
    try:
        register_views(spark)

        # 1. Comparaison des modèles de sentiment
        results, best_name, best_model = sm.train_and_compare(spark, sm.load_training_data(spark), args.sample or None)
        metrics = spark.createDataFrame(results).select(
            "model", "params", *[F.round(c, 4).alias(c) for c in ["accuracy", "precision", "recall", "f1", "auc"]],
            "tp", "fp", "tn", "fn", "train_seconds")
        print("\n=== Comparaison des modèles (jeu de test) ===")
        metrics.orderBy(F.desc("f1")).show(truncate=False)
        metrics.coalesce(1).write.mode("overwrite").parquet(uri(os.path.join(ANALYTICS_DIR, "ml_model_comparison")))
        print(f"[MLlib] meilleur modèle : {best_name} -> {sm.BEST_MODEL_PATH}")
        sm.save_model(best_model)

        # 2. Prédiction sur tout l'entrepôt (les analyses SQL l'utilisent ensuite via COALESCE)
        update_fact_post(spark, sm.load_model())
        spark.sql("""
            SELECT sentiment_label, sentiment_pred, COUNT(*) AS n, ROUND(AVG(sentiment_score), 3) AS score_moyen
            FROM fact_post GROUP BY sentiment_label, sentiment_pred ORDER BY 1, 2
        """).show()

        # 3. Détection de thèmes (LDA)
        if not args.skip_topics:
            topics_df, post_topics = topics.detect_topics(spark, k=args.k, sample_size=args.lda_sample)
            print("\n=== Thèmes détectés par LDA ===")
            topics_df.show(truncate=False)
            print("=== Correspondance thème LDA / thème des hashtags ===")
            topics.topic_vs_theme(spark, post_topics).show()
            topics_df.coalesce(1).write.mode("overwrite").parquet(uri(os.path.join(ANALYTICS_DIR, "lda_topics")))
            post_topics.write.mode("overwrite").parquet(uri(os.path.join(ANALYTICS_DIR, "post_topics")))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
