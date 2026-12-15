# SentiStream : analyse de l'opinion sur les réseaux sociaux avec Apache Spark

Projet du module *Processus décisionnel BigData* — Pr. BENHADDI Meriem.
Équipe : OUARHEZI Yassine, ZAHOUANI Yassine, EZZANDAOUY Asmae, EL KADIRI Hiba.

Rapport complet : [`docs/Rapport_SentiStream.pdf`](docs/Rapport_SentiStream.pdf).

SentiStream analyse 1,6 million de tweets réels (jeu Sentiment140, Stanford) avec Apache Spark :

| Brique Spark | Ce que fait l'application | Code |
|---|---|---|
| RDD, DataFrames | chargement, nettoyage, hashtags et mentions, Parquet partitionné | `sentistream/ingestion/` |
| Spark SQL | entrepôt en étoile et 8 analyses décisionnelles | `sentistream/warehouse/`, `sentistream/analytics/` |
| MLlib | prédiction du sentiment (3 modèles comparés), thèmes LDA | `sentistream/ml/` |
| Structured Streaming + Kafka | flux temps réel, fenêtres, alertes « bad buzz » | `sentistream/streaming/` |
| GraphX / GraphFrames | PageRank, communautés, composantes connexes | `sentistream/graph/` |
| Restitution | tableau de bord Streamlit en 6 onglets | `dashboard/app.py` |

## 1. Prérequis

- **Python 3.11 à 3.13** et **Java 17** (Spark 4 ne fonctionne pas avec Java 8).
- 8 Go de RAM minimum.
- **Windows uniquement :** Hadoop a besoin de `winutils.exe` et `hadoop.dll` (version 3.3.x ou 3.4.x)
  dans `hadoop/bin/` à la racine du projet, pour écrire les fichiers Parquet.
- **Docker Desktop** (facultatif) : seulement pour la source Kafka.

```powershell
pip install -r requirements.txt
```

Les connecteurs Spark (GraphFrames, Kafka) sont téléchargés automatiquement depuis Maven Central au
premier lancement.

## 2. Données

1. Télécharger https://cs.stanford.edu/people/alecmgo/trainingandtestdata.zip (80 Mo).
2. Extraire `training.1600000.processed.noemoticon.csv` dans `data/raw/sentiment140/`.
3. Préparer le jeu :

```powershell
python scripts/prepare_sentiment140.py
```

Pays, abonnés, likes et retweets n'existent pas dans Sentiment140 : ce script les **simule** de façon
reproductible. Ils ne servent qu'aux analyses par pays et par engagement.

## 3. Lancer le pipeline (dans l'ordre)

| Étape | Commande | Durée indicative |
|---|---|---|
| Ingestion, nettoyage, entrepôt | `python run_etl.py` | ≈ 10 min |
| Modèles MLlib et prédictions | `python run_ml.py` | 10 à 15 min |
| Analyses Spark SQL | `python run_sql.py` | ≈ 3 min |
| Graphe social | `python run_graph.py` | quelques minutes |

Les résultats sont écrits en Parquet dans `data/`. Sur un PC de 8 Go, il vaut mieux limiter Spark à
4 cœurs : `$env:SPARK_MASTER="local[4]"` avant les commandes. Si l'étape RDD de `run_etl.py` est très lente
sous Windows, le script `run_wsl.sh` lance le même code dans WSL Ubuntu.

Le modèle entraîné est fourni (`models/sentiment_best`) : on peut tester la prédiction sans réentraîner.

```powershell
python scripts/predict_sentiment.py "I love this phone" "worst day ever"
```

## 4. Tableau de bord et temps réel

```powershell
streamlit run dashboard/app.py          # http://localhost:8501
```

Démonstration complète en une commande (tableau de bord + flux avec un bad buzz simulé) :

```powershell
.\demo.ps1                # source fichiers JSON
.\demo.ps1 -Kafka         # source Kafka (Docker Desktop lancé)
```

L'onglet « Temps réel » se met à jour toutes les 10 secondes et affiche l'alerte quand plus de 65 % des
tweets d'une minute sont négatifs. Si PowerShell bloque le script :
`powershell -ExecutionPolicy Bypass -File .\demo.ps1`.

Sans le script :

```powershell
docker compose up -d                        # broker Kafka sur localhost:9092
python run_streaming.py --source kafka      # ou : python run_streaming.py (fichiers)
docker compose down
```

## 5. Options utiles

```powershell
python run_sql.py --only trending_hashtags bad_buzz_days   # certaines analyses seulement
python run_sql.py --explain trending_hashtags              # plan d'exécution Catalyst
python run_sql.py --shell                                  # écrire ses propres requêtes SQL
python run_ml.py --sample 200000 --k 8                     # taille d'échantillon, nombre de thèmes LDA
python run_streaming.py --duration 300 --rate 50 --buzz-at 120 --threshold 0.65
```

## 6. Structure

```
run_etl.py, run_sql.py, run_ml.py, run_graph.py, run_streaming.py   points d'entrée
sentistream/
  common/        session Spark (corrige JAVA_HOME, SPARK_HOME, port de l'interface sous Windows)
  ingestion/     lecture et nettoyage (DataFrames + RDD)
  warehouse/     schéma en étoile
  analytics/     8 requêtes Spark SQL
  ml/            classification du sentiment, LDA
  streaming/     producteur (fichiers / Kafka) et job Structured Streaming
  graph/         graphe social avec GraphFrames
dashboard/app.py tableau de bord Streamlit
scripts/         préparation des données, prédiction d'une phrase
models/          modèle de sentiment entraîné
docs/            rapport du projet
docker-compose.yml, demo.ps1                                       Kafka et démonstration
```

## À savoir sur les données

À partir du 17 juin 2009, Sentiment140 ne contient **que des tweets négatifs** (biais de collecte du jeu
d'origine). La chute du pourcentage de positifs en fin de période et les « bad buzz » des 18 et 24 juin
en découlent ; le rapport l'explique en détail.
