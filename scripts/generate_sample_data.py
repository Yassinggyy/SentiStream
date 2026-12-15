"""Génère un jeu de données synthétique au format Sentiment140 pour développer et tester.

Sortie (data/raw/) :
- tweets.csv : sans en-tête, colonnes target,id,date,flag,user,text[,likes,retweets]
  (target 0 = négatif, 4 = positif ; même format que Sentiment140)
- users.csv  : user,country,followers,signup_date

Le vrai Sentiment140 (training.1600000.processed.noemoticon.csv) peut être mis à la
place de tweets.csv : le job d'ingestion accepte les deux (colonnes likes/retweets absentes -> 0).
Usage : python scripts/generate_sample_data.py [nb_tweets] [nb_users]
"""
import csv
import os
import random
import sys
from datetime import datetime, timedelta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")

TOPICS = {
    "tech": ["#iphone", "#android", "#ai", "#chatgpt", "#windows"],
    "sport": ["#football", "#wydad", "#raja", "#championsleague", "#botola"],
    "entertainment": ["#netflix", "#music", "#cinema", "#gaming"],
    "travel": ["#ramadan", "#marrakech", "#travel", "#ryanair"],
    "telecom": ["#maroctelecom", "#orange", "#inwi", "#5g"],
}
SUBJECTS = {
    "tech": ["my new phone", "this update", "the battery", "the new app", "this laptop"],
    "sport": ["the match tonight", "the referee", "our team", "the final", "this coach"],
    "entertainment": ["this series", "the new album", "this movie", "the season finale", "this game"],
    "travel": ["my flight", "the hotel", "this trip", "the airport", "the train"],
    "telecom": ["my internet connection", "customer service", "the network", "my phone plan", "the 4g"],
}
POS = ["is amazing", "is so good", "made my day", "is the best", "works perfectly", "i love it",
       "is really great", "exceeded my expectations", "is awesome", "so happy with it"]
NEG = ["is terrible", "is so bad", "ruined my day", "is the worst", "keeps crashing", "i hate it",
       "is really disappointing", "is a waste of money", "is awful", "so angry right now"]
EXTRAS = ["", "", "", " lol", " !!!", " :)", " :(", " 😍", " 😡", " http://t.co/abc123", " www.example.com/x"]
COUNTRIES = ["MA", "MA", "MA", "FR", "FR", "ES", "US", "GB", "DZ", "TN", "SN", "CA"]


def main(n_tweets=20000, n_users=800, seed=42):
    rnd = random.Random(seed)
    os.makedirs(RAW, exist_ok=True)
    users = [f"user_{i:04d}" for i in range(n_users)]
    # quelques comptes très actifs / influents (loi de puissance)
    weights = [1 / (i + 1) ** 0.8 for i in range(n_users)]

    with open(os.path.join(RAW, "users.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["user", "country", "followers", "signup_date"])
        for i, u in enumerate(users):
            followers = int(50 + 200000 * weights[i] ** 2 * rnd.uniform(0.5, 1.5))
            signup = datetime(2015, 1, 1) + timedelta(days=rnd.randint(0, 3500))
            w.writerow([u, rnd.choice(COUNTRIES), followers, signup.date().isoformat()])

    start = datetime(2026, 11, 1)
    rows = []
    for i in range(n_tweets):
        topic = rnd.choice(list(TOPICS))
        positive = rnd.random() < (0.35 if topic == "telecom" else 0.6)
        text = f"{rnd.choice(SUBJECTS[topic])} {rnd.choice(POS if positive else NEG)}"
        for tag in rnd.sample(TOPICS[topic], k=rnd.choice([0, 1, 1, 2])):
            text += f" {tag}"
        if rnd.random() < 0.3:
            text = f"@{rnd.choices(users, weights=weights)[0]} " + text
        if rnd.random() < 0.1:
            text = f"RT @{rnd.choices(users, weights=weights)[0]}: " + text
        text += rnd.choice(EXTRAS)
        if rnd.random() < 0.2:
            text = text.upper() if rnd.random() < 0.3 else text.capitalize()
        ts = start + timedelta(seconds=rnd.randint(0, 30 * 24 * 3600))
        date_str = ts.strftime("%a %b %d %H:%M:%S UTC %Y")
        user = rnd.choices(users, weights=weights)[0]
        likes = int(rnd.expovariate(1 / 15))
        rts = int(likes * rnd.uniform(0, 0.4))
        rows.append([0 if not positive else 4, 1_000_000 + i, date_str, "NO_QUERY", user, text, likes, rts])

    # bruit volontaire pour tester le nettoyage
    rows += rnd.sample(rows, k=n_tweets // 100)                       # doublons
    for _ in range(n_tweets // 200):                                  # textes vides / lignes cassées
        r = list(rnd.choice(rows))
        r[5] = rnd.choice(["", "   ", None])
        rows.append(r)
    rnd.shuffle(rows)

    with open(os.path.join(RAW, "tweets.csv"), "w", newline="", encoding="utf-8") as f:
        csv.writer(f, quoting=csv.QUOTE_ALL).writerows(rows)
    print(f"{len(rows)} tweets et {n_users} utilisateurs écrits dans {RAW}")


if __name__ == "__main__":
    args = [int(a) for a in sys.argv[1:3]]
    main(*args)
