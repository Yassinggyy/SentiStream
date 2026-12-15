"""Simulateur de flux : rejoue des tweets Sentiment140 comme s'ils arrivaient maintenant.

Deux sorties possibles :
- "file"  : écrit un petit fichier JSON par lot dans data/stream/input/ (aucun service requis) ;
- "kafka" : publie chaque tweet dans un topic Kafka (nécessite un broker et `pip install kafka-python`).

Chaque message garde le format brut (target, post_id, date_raw, user, text, likes, retweets),
avec la date remplacée par l'heure actuelle : le job de streaming réutilise le même nettoyage
que le batch.

On peut provoquer un « bad buzz » : pendant --buzz-seconds, on ne rejoue que des tweets
négatifs, pour vérifier que les alertes se déclenchent.
"""
import argparse
import csv
import json
import os
import random
import time
from datetime import datetime, timezone

from sentistream.common.paths import DATA_DIR, RAW_DIR

STREAM_INPUT = os.path.join(DATA_DIR, "stream", "input")
SOURCE_CSV = os.path.join(RAW_DIR, "sentiment140", "tweets.csv")


def load_pool(path: str, max_rows: int, seed: int = 7):
    """Échantillon aléatoire de tweets (réservoir) pour ne pas tout charger en mémoire."""
    rnd = random.Random(seed)
    pool = []
    with open(path, encoding="utf-8", newline="") as f:
        for i, row in enumerate(csv.reader(f)):
            if len(pool) < max_rows:
                pool.append(row)
            else:
                j = rnd.randint(0, i)
                if j < max_rows:
                    pool[j] = row
    return pool


def to_message(row, now: datetime) -> dict:
    target, tid, _, flag, user, text, likes, retweets = (row + ["0", "0"])[:8]
    return {
        "target": int(target), "post_id": int(tid),
        "date_raw": now.strftime("%a %b %d %H:%M:%S UTC %Y"),
        "query_flag": flag, "user": user, "text": text,
        "likes": int(likes or 0), "retweets": int(retweets or 0),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sink", choices=["file", "kafka"], default="file")
    p.add_argument("--rate", type=int, default=50, help="tweets par seconde")
    p.add_argument("--batch-seconds", type=float, default=2.0, help="un fichier toutes les N secondes")
    p.add_argument("--duration", type=int, default=300, help="durée en secondes (0 = sans fin)")
    p.add_argument("--buzz-at", type=int, default=120, help="début du bad buzz (s), -1 = aucun")
    p.add_argument("--buzz-seconds", type=int, default=60)
    p.add_argument("--pool", type=int, default=100000, help="tweets chargés pour la relecture")
    p.add_argument("--kafka-servers", default="localhost:9092")
    p.add_argument("--topic", default="tweets")
    args = p.parse_args()

    pool = load_pool(SOURCE_CSV, args.pool)
    negatives = [r for r in pool if r[0] == "0"]
    print(f"[producteur] {len(pool)} tweets chargés, envoi de {args.rate}/s vers {args.sink}")

    producer = None
    if args.sink == "kafka":
        from kafka import KafkaProducer  # import local : dépendance optionnelle
        producer = KafkaProducer(bootstrap_servers=args.kafka_servers,
                                 value_serializer=lambda m: json.dumps(m).encode("utf-8"))
    else:
        os.makedirs(STREAM_INPUT, exist_ok=True)

    rnd = random.Random(11)
    start, batch_no, sent = time.time(), 0, 0
    per_batch = max(1, int(args.rate * args.batch_seconds))
    while args.duration == 0 or time.time() - start < args.duration:
        elapsed = time.time() - start
        buzz = args.buzz_at >= 0 and args.buzz_at <= elapsed < args.buzz_at + args.buzz_seconds
        source = negatives if buzz else pool
        now = datetime.now(timezone.utc)
        msgs = [to_message(rnd.choice(source), now) for _ in range(per_batch)]

        if producer:
            for m in msgs:
                producer.send(args.topic, m)
            producer.flush()
        else:
            # écriture atomique : Spark ne doit pas lire un fichier à moitié écrit
            name = f"batch_{int(now.timestamp() * 1000)}_{batch_no:06d}.json"
            tmp = os.path.join(STREAM_INPUT, "." + name + ".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                f.write("\n".join(json.dumps(m, ensure_ascii=False) for m in msgs))
            os.replace(tmp, os.path.join(STREAM_INPUT, name))

        batch_no += 1
        sent += len(msgs)
        if batch_no % 10 == 0:
            print(f"[producteur] {sent} tweets envoyés{' (BAD BUZZ en cours)' if buzz else ''}")
        time.sleep(max(0.0, start + batch_no * args.batch_seconds - time.time()))
    print(f"[producteur] terminé : {sent} tweets")


if __name__ == "__main__":
    main()
