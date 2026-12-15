"""Prépare le vrai jeu Sentiment140 (Stanford, 1,6 million de tweets de 2009) pour le pipeline.

Le texte, l'auteur, la date et le sentiment sont RÉELS.
Sentiment140 ne contient ni likes, ni retweets, ni profil d'utilisateur : ces champs sont
SIMULÉS ici (de façon déterministe, à partir d'un hachage du nom d'utilisateur / de l'id)
uniquement pour alimenter les analyses SQL d'engagement et par pays.

Entrée  : data/raw/sentiment140/training.1600000.processed.noemoticon.csv (latin-1)
Sorties : data/raw/sentiment140/tweets.csv (UTF-8, + likes, retweets simulés)
          data/raw/sentiment140/users.csv  (pays, abonnés, inscription simulés)
Usage   : python scripts/prepare_sentiment140.py
"""
import csv
import hashlib
import math
import os
from datetime import date, timedelta

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(ROOT, "data", "raw", "sentiment140")
SRC = os.path.join(DIR, "training.1600000.processed.noemoticon.csv")

# répartition approximative des utilisateurs de Twitter en 2009
COUNTRIES = ["US"] * 50 + ["GB"] * 10 + ["CA"] * 6 + ["BR"] * 6 + ["AU"] * 4 + ["IN"] * 4 + \
            ["FR"] * 3 + ["DE"] * 3 + ["MA"] * 2 + ["ES"] * 2 + ["NL"] * 2 + ["PH"] * 3 + ["JP"] * 5


def h(s: str, salt: str) -> float:
    """Nombre pseudo-aléatoire dans [0, 1[ stable pour une même chaîne."""
    return int(hashlib.md5((salt + s).encode()).hexdigest()[:12], 16) / 16 ** 12


def main():
    users = {}
    n = 0
    with open(SRC, encoding="latin-1", newline="") as fin, \
            open(os.path.join(DIR, "tweets.csv"), "w", encoding="utf-8", newline="") as fout:
        w = csv.writer(fout, quoting=csv.QUOTE_ALL)
        for row in csv.reader(fin):
            target, tid, dt, flag, user, text = row
            u = users.setdefault(user.lower(), [user.lower(), 0])
            u[1] += 1
            # engagement : loi exponentielle, un peu plus élevé pour les comptes très actifs
            likes = int(-math.log(1 - h(tid, "likes")) * 4)
            retweets = int(likes * h(tid, "rt") * 0.4)
            w.writerow([target, tid, dt, flag, user, text, likes, retweets])
            n += 1

    with open(os.path.join(DIR, "users.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["user", "country", "followers", "signup_date"])
        for name, nb_tweets in users.values():
            country = COUNTRIES[int(h(name, "country") * len(COUNTRIES))]
            followers = int(math.exp(3 + 3 * h(name, "followers")) * (1 + math.log1p(nb_tweets)))
            signup = date(2006, 7, 1) + timedelta(days=int(h(name, "signup") * 1000))
            w.writerow([name, country, followers, signup.isoformat()])

    print(f"{n} tweets et {len(users)} utilisateurs écrits dans {DIR}")


if __name__ == "__main__":
    main()
