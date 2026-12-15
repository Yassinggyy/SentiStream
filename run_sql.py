"""Analyses Spark SQL sur l'entrepôt (lancer run_etl.py avant).

Usage :
    python run_sql.py                                   # toutes les analyses
    python run_sql.py --only top_users bad_buzz_days    # certaines analyses
    python run_sql.py --explain trending_hashtags       # + plan d'exécution Catalyst
    python run_sql.py --shell                           # saisir ses propres requêtes SQL
"""
import argparse

from sentistream.analytics import sql_analytics
from sentistream.common.spark_session import get_spark


def sql_shell(spark):
    print("Tables : fact_post, dim_user, dim_time, dim_hashtag, bridge_post_hashtag, edge_interaction")
    print("Vues   : v_post, v_post_hashtag. Terminer une requête par ';', 'exit' pour quitter.")
    buf = []
    while True:
        line = input("sql> " if not buf else "...> ")
        if line.strip().lower() in ("exit", "quit"):
            break
        buf.append(line)
        if line.rstrip().endswith(";"):
            try:
                spark.sql(" ".join(buf).rstrip().rstrip(";")).show(50, truncate=False)
            except Exception as e:  # erreur SQL : on l'affiche et on continue
                print("Erreur :", str(e).splitlines()[0])
            buf = []


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--only", nargs="*", choices=list(sql_analytics.QUERIES), help="analyses à lancer")
    p.add_argument("--explain", choices=list(sql_analytics.QUERIES), help="affiche le plan d'une analyse")
    p.add_argument("--no-save", action="store_true")
    p.add_argument("--shell", action="store_true")
    args = p.parse_args()

    spark = get_spark("SentiStream-SQL")
    try:
        if args.shell:
            sql_analytics.create_views(spark)
            sql_shell(spark)
        else:
            sql_analytics.run(spark, args.only, save=not args.no_save, explain=args.explain)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
