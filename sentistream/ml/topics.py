"""Étape 4b : détection automatique des thèmes de discussion avec LDA (MLlib, non supervisé).

Les hashtags sont retirés du texte pour que LDA trouve les thèmes à partir des mots seuls ;
on compare ensuite les thèmes trouvés aux thèmes connus des hashtags.
"""
from pyspark.ml import Pipeline
from pyspark.ml.clustering import LDA
from pyspark.ml.feature import CountVectorizer, RegexTokenizer, StopWordsRemover
from pyspark.ml.functions import vector_to_array
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

# mots d'opinion et mots de remplissage des tweets : utiles pour le sentiment,
# mais ils brouillent les thèmes
OPINION_WORDS = ["good", "great", "love", "like", "happy", "bad", "hate", "sad", "awesome", "amazing",
                 "best", "worst", "sorry", "thanks", "thank", "lol", "haha", "omg", "yeah", "yes", "oh",
                 "im", "i'm", "it's", "can't", "don't", "didn't", "u", "ur", "just", "get", "got", "go",
                 "going", "know", "really", "now", "one", "still", "want", "think", "back", "well",
                 "quot", "amp", "much", "see", "lt", "gt", "rt", "would", "could", "need", "make", "new"]


def detect_topics(spark: SparkSession, k: int = 8, max_iter: int = 30, vocab_size: int = 3000,
                  sample_size: int = None):
    docs = (spark.table("fact_post")
            .select("post_id", F.trim(F.regexp_replace("text_clean", r"#\w+", " ")).alias("text"))
            .filter(F.length("text") > 0))
    if sample_size:
        total = docs.count()
        if total > sample_size:
            docs = docs.sample(fraction=sample_size / total, seed=42)

    stop = StopWordsRemover.loadDefaultStopWords("english") + OPINION_WORDS
    pipeline = Pipeline(stages=[
        RegexTokenizer(inputCol="text", outputCol="tokens", pattern=r"[^a-z0-9']+", minTokenLength=2),
        StopWordsRemover(inputCol="tokens", outputCol="words", stopWords=stop),
        CountVectorizer(inputCol="words", outputCol="features", vocabSize=vocab_size, minDF=5),
        LDA(k=k, maxIter=max_iter, seed=42, optimizer="online", topicDistributionCol="topic_dist"),
    ])
    model = pipeline.fit(docs)
    vocab = model.stages[2].vocabulary
    lda = model.stages[3]

    topics = [(int(r["topic"]), [vocab[i] for i in r["termIndices"]],
               [round(float(w), 4) for w in r["termWeights"]])
              for r in lda.describeTopics(8).collect()]
    topics_df = spark.createDataFrame(topics, "topic int, top_terms array<string>, weights array<double>")

    post_topics = (model.transform(docs)
                   .withColumn("dist", vector_to_array("topic_dist"))
                   .withColumn("topic", F.expr("array_position(dist, array_max(dist)) - 1").cast("int"))
                   .withColumn("topic_prob", F.round(F.array_max("dist"), 4))
                   .select("post_id", "topic", "topic_prob"))
    return topics_df, post_topics


def topic_vs_theme(spark: SparkSession, post_topics: DataFrame) -> DataFrame:
    """Pour chaque thème LDA : thème de hashtag dominant et pureté (part des posts de ce thème)."""
    post_topics.createOrReplaceTempView("post_topic")
    return spark.sql("""
        WITH c AS (
            SELECT pt.topic, h.theme, COUNT(*) AS n
            FROM post_topic pt
            JOIN bridge_post_hashtag b ON pt.post_id = b.post_id
            JOIN dim_hashtag h         ON b.hashtag_id = h.hashtag_id
            GROUP BY pt.topic, h.theme
        )
        SELECT topic, theme AS theme_dominant, n AS nb_posts,
               ROUND(n * 100.0 / total, 1) AS purete_pct
        FROM (SELECT *, ROW_NUMBER() OVER (PARTITION BY topic ORDER BY n DESC) AS rn,
                        SUM(n) OVER (PARTITION BY topic) AS total
              FROM c)
        WHERE rn = 1
        ORDER BY topic
    """)
