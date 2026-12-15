"""Étape 4a : classification du sentiment avec Spark MLlib.

- Pipeline : RegexTokenizer -> StopWordsRemover (en gardant les négations) -> NGram(2)
             -> HashingTF (mots + bigrammes) -> IDF -> classifieur
- Comparaison : Logistic Regression (réglée par CrossValidator), Naive Bayes, Random Forest
- Évaluation : accuracy, précision, rappel, F1, AUC, matrice de confusion
- Le meilleur modèle est sauvegardé dans models/sentiment_best et réutilisé par le streaming.
"""
import os
import time

from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import LogisticRegression, NaiveBayes, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.ml.feature import IDF, HashingTF, NGram, RegexTokenizer, StopWordsRemover, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

from sentistream.common.paths import PROJECT_ROOT, uri

MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
BEST_MODEL_PATH = os.path.join(MODELS_DIR, "sentiment_best")

# "not good" et "good" n'ont pas le même sens : on retire les négations de la liste des mots vides.
NEGATIONS = {"not", "no", "nor", "never", "don't", "didn't", "doesn't", "isn't", "wasn't",
             "aren't", "won't", "can't", "couldn't", "shouldn't", "wouldn't"}


def stop_words():
    # appelé après le démarrage de Spark (la liste par défaut est lue dans la JVM)
    return [w for w in StopWordsRemover.loadDefaultStopWords("english") if w not in NEGATIONS]

NUM_FEATURES = 1 << 16


def feature_stages():
    """Étapes communes : texte -> vecteur TF-IDF (unigrammes + bigrammes)."""
    return [
        RegexTokenizer(inputCol="text_clean", outputCol="tokens", pattern=r"[^a-z0-9#']+", minTokenLength=2),
        StopWordsRemover(inputCol="tokens", outputCol="words", stopWords=stop_words()),
        NGram(n=2, inputCol="words", outputCol="bigrams"),
        HashingTF(inputCol="words", outputCol="tf_uni", numFeatures=NUM_FEATURES),
        HashingTF(inputCol="bigrams", outputCol="tf_bi", numFeatures=NUM_FEATURES),
        VectorAssembler(inputCols=["tf_uni", "tf_bi"], outputCol="tf"),
        IDF(inputCol="tf", outputCol="features", minDocFreq=3),
        # version compacte (4 096 dimensions, mots seuls) pour la forêt aléatoire, trop gourmande
        # en mémoire sur 131 072 dimensions
        HashingTF(inputCol="words", outputCol="tf_small", numFeatures=1 << 12),
        IDF(inputCol="tf_small", outputCol="features_small", minDocFreq=3),
    ]


def load_training_data(spark: SparkSession) -> DataFrame:
    return (spark.table("fact_post")
            .filter(F.col("sentiment_label").isNotNull())
            .select("post_id", "text_clean", F.col("sentiment_label").cast("double").alias("label")))


def evaluate(pred: DataFrame) -> dict:
    mc = MulticlassClassificationEvaluator(labelCol="label", predictionCol="prediction")
    auc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="probability",
                                        metricName="areaUnderROC").evaluate(pred)
    cm = {(int(r["label"]), int(r["prediction"])): r["count"]
          for r in pred.groupBy("label", "prediction").count().collect()}
    return {
        "accuracy": mc.setMetricName("accuracy").evaluate(pred),
        "precision": mc.setMetricName("weightedPrecision").evaluate(pred),
        "recall": mc.setMetricName("weightedRecall").evaluate(pred),
        "f1": mc.setMetricName("f1").evaluate(pred),
        "auc": auc,
        "tn": cm.get((0, 0), 0), "fp": cm.get((0, 1), 0),
        "fn": cm.get((1, 0), 0), "tp": cm.get((1, 1), 0),
    }


def candidates():
    """Les trois modèles comparés. La régression logistique est réglée par validation croisée."""
    lr = LogisticRegression(maxIter=50)
    lr_grid = (ParamGridBuilder()
               .addGrid(lr.regParam, [0.01, 0.1])
               .addGrid(lr.elasticNetParam, [0.0, 0.5])
               .build())
    lr_cv = CrossValidator(estimator=lr, estimatorParamMaps=lr_grid, numFolds=3, parallelism=2,
                           evaluator=BinaryClassificationEvaluator(metricName="areaUnderROC"))
    return {
        "logistic_regression": lr_cv,
        "naive_bayes": NaiveBayes(modelType="multinomial", smoothing=1.0),
        # forêt allégée pour tenir dans 3 Go : features compactes, arbres moins profonds
        "random_forest": RandomForestClassifier(featuresCol="features_small", numTrees=30, maxDepth=8,
                                                maxBins=16, featureSubsetStrategy="sqrt",
                                                subsamplingRate=0.5, maxMemoryInMB=256, seed=42),
    }


RF_TRAIN_SIZE = 60000   # la forêt est entraînée sur un sous-échantillon (mémoire)


def train_and_compare(spark: SparkSession, data: DataFrame, sample_size: int = None):
    """sample_size : nombre approximatif de tweets utilisés (échantillon stratifié par classe),
    pour garder un temps d'entraînement raisonnable sur un portable. None = tout."""
    if sample_size:
        total = data.count()
        if total > sample_size:
            frac = sample_size / total
            data = data.sampleBy("label", fractions={0.0: frac, 1.0: frac}, seed=42)
    train, test = data.randomSplit([0.8, 0.2], seed=42)
    train.cache(); test.cache()
    print(f"[MLlib] entraînement : {train.count()} | test : {test.count()}")

    # Les features sont calculées une seule fois puis partagées par les trois modèles.
    feat_model = Pipeline(stages=feature_stages()).fit(train)
    train_f = feat_model.transform(train).select("label", "features", "features_small").cache()
    test_f = feat_model.transform(test).select("label", "features", "features_small").cache()

    results, fitted = [], {}
    for name, estimator in candidates().items():
        t0 = time.time()
        if name == "random_forest":
            # on libère les vecteurs de 131 072 dimensions avant la forêt
            n_train = train_f.count()
            train_f.unpersist()
            rf_train = train_f.select("label", "features_small")
            if n_train > RF_TRAIN_SIZE:
                rf_train = rf_train.sample(fraction=RF_TRAIN_SIZE / n_train, seed=42)
            model = estimator.fit(rf_train.cache())
        else:
            model = estimator.fit(train_f)
        metrics = evaluate(model.transform(test_f))
        metrics.update(model=name, train_seconds=round(time.time() - t0, 1))
        if name == "logistic_regression":
            best = model.bestModel
            metrics["params"] = f"regParam={best.getRegParam()}, elasticNet={best.getElasticNetParam()}"
            model = best
        else:
            metrics["params"] = ""
        results.append(metrics)
        fitted[name] = model
        print(f"[MLlib] {name:<20} accuracy={metrics['accuracy']:.4f} f1={metrics['f1']:.4f} "
              f"auc={metrics['auc']:.4f} ({metrics['train_seconds']} s) {metrics['params']}")

    best_name = max(results, key=lambda m: m["f1"])["model"]
    # Pipeline final = étapes de features déjà entraînées + meilleur classifieur
    best_pipeline = PipelineModel(stages=feat_model.stages + [fitted[best_name]])
    return results, best_name, best_pipeline


def score(model: PipelineModel, df: DataFrame) -> DataFrame:
    """Ajoute sentiment_pred (0/1) et sentiment_score (probabilité d'être positif)."""
    return (model.transform(df)
            .withColumn("sentiment_pred", F.col("prediction").cast("int"))
            .withColumn("sentiment_score", F.round(vector_to_array("probability")[1], 4)))


def save_model(model: PipelineModel, path: str = BEST_MODEL_PATH) -> None:
    model.write().overwrite().save(uri(path))


def load_model(path: str = BEST_MODEL_PATH) -> PipelineModel:
    return PipelineModel.load(uri(path))
