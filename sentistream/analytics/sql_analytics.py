"""Étape 3 : analyses décisionnelles avec Spark SQL sur l'entrepôt en étoile.

Chaque analyse est une requête SQL nommée. Les résultats sont écrits dans
data/analytics/<nom> (Parquet) pour être relus par le tableau de bord.
"""
import os

from pyspark.sql import DataFrame, SparkSession

from sentistream.common.paths import DATA_DIR, uri
from sentistream.warehouse.build_star_schema import register_views

ANALYTICS_DIR = os.path.join(DATA_DIR, "analytics")

# Vue de base réutilisée par toutes les analyses : le fait enrichi par ses dimensions.
# COALESCE : on utilise la prédiction du modèle quand elle existe, sinon le label d'origine.
BASE_VIEWS = {
    "v_post": """
        SELECT f.post_id, f.created_at, f.date, f.likes, f.retweets, f.is_retweet, f.n_words,
               COALESCE(f.sentiment_pred, f.sentiment_label) AS sentiment,
               t.hour, t.day_name, t.week, t.is_weekend,
               u.user_id, u.username, u.country, u.followers
        FROM fact_post f
        JOIN dim_time  t ON f.time_id = t.time_id
        JOIN dim_user  u ON f.user_id = u.user_id
    """,
    "v_post_hashtag": """
        SELECT p.*, h.hashtag, h.theme
        FROM v_post p
        JOIN bridge_post_hashtag b ON p.post_id = b.post_id
        JOIN dim_hashtag h         ON b.hashtag_id = h.hashtag_id
    """,
}

QUERIES = {
    # 1. Top 5 des hashtags de chaque jour (fonction de fenêtrage RANK)
    "top_hashtags_daily": """
        SELECT date, hashtag, theme, nb_posts, rang
        FROM (
            SELECT date, hashtag, theme, COUNT(*) AS nb_posts,
                   RANK() OVER (PARTITION BY date ORDER BY COUNT(*) DESC) AS rang
            FROM v_post_hashtag
            GROUP BY date, hashtag, theme
        )
        WHERE rang <= 5
        ORDER BY date, rang
    """,

    # 2. Volume et sentiment par jour, avec moyenne glissante sur 7 jours
    "daily_volume_sentiment": """
        SELECT date, nb_posts, pct_positif,
               ROUND(AVG(pct_positif) OVER (ORDER BY date ROWS BETWEEN 6 PRECEDING AND CURRENT ROW), 1)
                   AS pct_positif_moy_7j,
               SUM(nb_posts) OVER (ORDER BY date) AS cumul_posts
        FROM (
            SELECT date, COUNT(*) AS nb_posts, ROUND(AVG(sentiment) * 100, 1) AS pct_positif
            FROM v_post
            GROUP BY date
        )
        ORDER BY date
    """,

    # 3. Profil horaire : à quelle heure parle-t-on, et sur quel ton ? (semaine vs week-end)
    "hourly_profile": """
        SELECT hour,
               SUM(CASE WHEN NOT is_weekend THEN 1 ELSE 0 END)                     AS posts_semaine,
               SUM(CASE WHEN is_weekend THEN 1 ELSE 0 END)                         AS posts_weekend,
               ROUND(AVG(sentiment) * 100, 1)                                      AS pct_positif
        FROM v_post
        GROUP BY hour
        ORDER BY hour
    """,

    # 4. Utilisateurs les plus actifs et les plus engageants
    "top_users": """
        SELECT username, country, followers,
               COUNT(*)                                   AS nb_posts,
               SUM(likes + retweets)                      AS engagement,
               ROUND(AVG(likes + retweets), 1)            AS engagement_moyen,
               ROUND(AVG(sentiment) * 100, 1)             AS pct_positif,
               DENSE_RANK() OVER (ORDER BY COUNT(*) DESC) AS rang_activite
        FROM v_post
        GROUP BY username, country, followers
        ORDER BY nb_posts DESC
        LIMIT 20
    """,

    # 5. Sentiment par thème et par pays, avec sous-totaux (ROLLUP)
    "sentiment_theme_country": """
        SELECT COALESCE(theme, 'TOUS')    AS theme,
               COALESCE(country, 'TOUS')  AS country,
               COUNT(DISTINCT post_id)    AS nb_posts,
               ROUND(AVG(sentiment) * 100, 1) AS pct_positif
        FROM v_post_hashtag
        GROUP BY ROLLUP(theme, country)
        HAVING COUNT(DISTINCT post_id) >= 20
        ORDER BY theme, nb_posts DESC
    """,

    # 6. Hashtags en tendance : croissance d'une semaine sur l'autre (LAG)
    "trending_hashtags": """
        WITH semaines_completes AS (          -- une semaine partielle fausserait la croissance
            SELECT week FROM v_post GROUP BY week HAVING COUNT(DISTINCT date) = 7
        ),
        hebdo AS (
            SELECT hashtag, week, COUNT(*) AS nb_posts
            FROM v_post_hashtag
            WHERE week IN (SELECT week FROM semaines_completes)
            GROUP BY hashtag, week
        ),
        evolution AS (
            SELECT hashtag, week, nb_posts,
                   LAG(nb_posts) OVER (PARTITION BY hashtag ORDER BY week) AS nb_semaine_prec
            FROM hebdo
        )
        SELECT hashtag, week, nb_posts, nb_semaine_prec,
               ROUND((nb_posts - nb_semaine_prec) * 100.0 / nb_semaine_prec, 1) AS croissance_pct,
               RANK() OVER (PARTITION BY week ORDER BY (nb_posts - nb_semaine_prec) * 1.0 / nb_semaine_prec DESC)
                   AS rang_tendance
        FROM evolution
        WHERE nb_semaine_prec >= 10          -- croissance non significative sur de petits volumes
        ORDER BY week, rang_tendance
    """,

    # 7. Comptes les plus cités (mentions + retweets reçus) : une première mesure d'influence,
    #    qui sera comparée au PageRank calculé avec GraphX/GraphFrames.
    "most_cited_accounts": """
        SELECT u.username, u.country, u.followers,
               SUM(CASE WHEN e.type = 'mention' THEN e.weight ELSE 0 END) AS nb_mentions,
               SUM(CASE WHEN e.type = 'retweet' THEN e.weight ELSE 0 END) AS nb_retweets,
               COUNT(DISTINCT e.src_user_id)                              AS nb_comptes_distincts,
               SUM(e.weight)                                              AS total_citations
        FROM edge_interaction e
        JOIN dim_user u ON e.dst_user_id = u.user_id
        GROUP BY u.username, u.country, u.followers
        ORDER BY total_citations DESC
        LIMIT 20
    """,

    # 8. Détection de « bad buzz » sur l'historique : jours où la part de messages négatifs
    #    d'un thème dépasse sa moyenne de plus de 2 écarts-types (jours d'au moins 50 messages).
    "bad_buzz_days": """
        WITH jour_theme AS (
            SELECT theme, date, COUNT(*) AS nb_posts,
                   ROUND((1 - AVG(sentiment)) * 100, 1) AS pct_negatif
            FROM v_post_hashtag
            GROUP BY theme, date
            HAVING COUNT(*) >= 50            -- un pourcentage sur quelques messages n'a pas de sens
        ),
        stats AS (
            SELECT *,
                   AVG(pct_negatif)    OVER (PARTITION BY theme) AS moy_theme,
                   STDDEV(pct_negatif) OVER (PARTITION BY theme) AS ecart_type_theme
            FROM jour_theme
        )
        SELECT theme, date, nb_posts, pct_negatif,
               ROUND(moy_theme, 1) AS moy_theme,
               ROUND((pct_negatif - moy_theme) / ecart_type_theme, 2) AS z_score
        FROM stats
        WHERE pct_negatif > moy_theme + 2 * ecart_type_theme
        ORDER BY z_score DESC
    """,
}


def create_views(spark: SparkSession) -> None:
    register_views(spark)
    for name, sql in BASE_VIEWS.items():
        spark.sql(f"CREATE OR REPLACE TEMP VIEW {name} AS {sql}")


def run_query(spark: SparkSession, name: str) -> DataFrame:
    return spark.sql(QUERIES[name])


def run(spark: SparkSession, names=None, save: bool = True, show_rows: int = 10, explain: str = None) -> dict:
    create_views(spark)
    results = {}
    for name in names or QUERIES:
        df = run_query(spark, name).cache()
        n = df.count()
        print(f"\n=== {name} ({n} lignes) ===")
        df.show(show_rows, truncate=False)
        if save:
            df.coalesce(1).write.mode("overwrite").parquet(uri(os.path.join(ANALYTICS_DIR, name)))
        results[name] = df
    if explain:
        print(f"\n=== Plan d'exécution (Catalyst) : {explain} ===")
        run_query(spark, explain).explain(mode="formatted")
    if save:
        print(f"\nRésultats écrits dans {ANALYTICS_DIR}")
    return results
