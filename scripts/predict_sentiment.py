"""Prédit le sentiment de phrases libres avec le modèle MLlib sauvegardé (démonstration).

    python scripts/predict_sentiment.py "I love this new phone" "worst day ever, so tired"
    python scripts/predict_sentiment.py            # phrases d'exemple, puis saisie libre (ligne vide = fin)

Même chaîne que le batch et le streaming : nettoyage Spark (clean) puis modèle (score).
Le modèle a été entraîné sur des tweets anglais de 2009 : les phrases doivent être en anglais.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sentistream.common.spark_session import get_spark  # noqa: E402
from sentistream.ingestion.ingest_clean import RAW_SCHEMA, clean  # noqa: E402
from sentistream.ml.sentiment_model import load_model, score  # noqa: E402

EXEMPLES = [
    "I love this new phone, best purchase ever!",
    "worst day ever, my flight got cancelled again",
    "not bad at all, I actually enjoyed the movie",
    "great, another monday morning in the rain...",
]


def predire(spark, model, phrases):
    rows = [(0, i, "Mon Jun 01 12:00:00 UTC 2009", "NO_QUERY", "demo", t, 0, 0) for i, t in enumerate(phrases)]
    df = score(model, clean(spark.createDataFrame(rows, RAW_SCHEMA), dedupe=False))
    for r in df.select("post_id", "sentiment_pred", "sentiment_score").orderBy("post_id").collect():
        label = "POSITIF " if r.sentiment_pred == 1 else "NÉGATIF "
        print(f"  {label} (proba positif {r.sentiment_score:.2f})  {phrases[r.post_id]}")


def main():
    spark = get_spark("SentiStream-Prediction")
    print("Chargement du modèle...")
    model = load_model()
    phrases = sys.argv[1:] or EXEMPLES
    predire(spark, model, phrases)
    if not sys.argv[1:]:
        print("\nTapez une phrase en anglais (ligne vide pour quitter) :")
        while True:
            try:
                t = input("> ").strip()
            except EOFError:
                break
            if not t:
                break
            predire(spark, model, [t])
    spark.stop()


if __name__ == "__main__":
    main()
