"""Tableau de bord SentiStream (Streamlit).

Lit uniquement les résultats déjà calculés par Spark (Parquet), donc il s'ouvre en quelques
secondes sans lancer Spark :
    streamlit run dashboard/app.py
Pour l'onglet « Temps réel », lancer en parallèle : python run_streaming.py
"""
import math
import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pyarrow.parquet as pq
import streamlit as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANALYTICS = os.path.join(ROOT, "data", "analytics")
WAREHOUSE = os.path.join(ROOT, "data", "warehouse")
STREAM_OUT = os.path.join(ROOT, "data", "stream", "output")

# Palette de référence (guide dataviz) : bleu = positif, rouge = négatif (paire divergente),
# ordre catégoriel fixe pour les séries.
POS, NEG = "#257de0", "#ec4647"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GRID = "rgba(128, 128, 128, 0.2)"   # grille discrète, lisible en clair et en sombre

st.set_page_config(page_title="SentiStream", page_icon="📊", layout="wide")


# --------------------------------------------------------------------------- données
@st.cache_data(ttl=300)
def load(name: str) -> pd.DataFrame | None:
    path = os.path.join(ANALYTICS, name)
    return pd.read_parquet(path) if os.path.exists(path) else None


@st.cache_data(ttl=600)
def row_count(table: str) -> int | None:
    path = os.path.join(WAREHOUSE, table)
    if not os.path.exists(path):
        return None
    return pq.ParquetDataset(path).read(columns=[]).num_rows


def load_stream(name: str) -> pd.DataFrame | None:
    path = os.path.join(STREAM_OUT, name)
    if not os.path.exists(path):
        return None
    try:
        return pd.read_parquet(path)
    except Exception:          # fichier en cours d'écriture par Spark : on réessaiera
        return None


def style(fig, height=320, legend=True):
    # fonds laissés au thème Streamlit (clair ou sombre) ; seules les séries ont une couleur fixe
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10),
                      showlegend=legend, legend=dict(orientation="h", y=1.12, x=0, title=None))
    fig.update_xaxes(showgrid=False, title=None)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, title=None)
    return fig


def missing(cmd: str):
    st.info(f"Pas encore de résultats : lancer `{cmd}`.")


# --------------------------------------------------------------------------- en-tête
st.title("SentiStream")
st.caption("Analyse de l'opinion sur les réseaux sociaux avec Apache Spark — Sentiment140 "
           "(1,6 M tweets réels, 2009). Pays, abonnés, likes et retweets sont **simulés**.")

daily = load("daily_volume_sentiment")
models = load("ml_model_comparison")
gsum = load("graph_summary")

k1, k2, k3, k4, k5 = st.columns(5)
if daily is not None:
    k1.metric("Tweets analysés", f"{int(daily.nb_posts.sum()):,}".replace(",", " "))
    pos = (daily.nb_posts * daily.pct_positif).sum() / daily.nb_posts.sum()
    k2.metric("Positifs (prédits)", f"{pos:.1f} %")
users = row_count("dim_user")
if users:
    k3.metric("Comptes", f"{users:,}".replace(",", " "))
if models is not None:
    best = models.sort_values("f1", ascending=False).iloc[0]
    k4.metric("Précision du modèle", f"{best.accuracy * 100:.1f} %", help=f"{best.model}, AUC {best.auc:.3f}")
if gsum is not None:
    k5.metric("Interactions (graphe)", f"{int(gsum.nb_interactions.iloc[0]):,}".replace(",", " "))

tabs = st.tabs(["Vue d'ensemble", "Hashtags", "Utilisateurs", "Modèles ML", "Graphe social", "Temps réel"])

# --------------------------------------------------------------------------- 1. vue d'ensemble
with tabs[0]:
    if daily is None:
        missing("python run_sql.py")
    else:
        d = daily.sort_values("date")
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Volume de tweets par jour")
            fig = px.bar(d, x="date", y="nb_posts", color_discrete_sequence=[SERIES[0]],
                         labels={"nb_posts": "Tweets", "date": "Date"})
            st.plotly_chart(style(fig, legend=False), use_container_width=True)
        with c2:
            st.subheader("Part de tweets positifs (prédite)")
            fig = go.Figure()
            fig.add_scatter(x=d.date, y=d.pct_positif, mode="markers", name="Jour",
                            marker=dict(size=8, color=POS, opacity=0.45))
            fig.add_scatter(x=d.date, y=d.pct_positif_moy_7j, mode="lines", name="Moyenne 7 jours",
                            line=dict(width=2, color=POS))
            fig.update_yaxes(ticksuffix=" %")
            st.plotly_chart(style(fig), use_container_width=True)
        st.caption("Attention, biais de collecte du jeu Sentiment140 : à partir du 17 juin 2009 il ne "
                   "contient **que des tweets négatifs** (0 % de vrais positifs) ; la chute de la courbe "
                   "vient de là, et les ~30 % de positifs prédits ces jours-là sont des erreurs du modèle. "
                   "Sur l'ensemble, le modèle prédit 56,6 % de positifs pour 49,9 % réels. "
                   "Les jours manquants sont absents du jeu.")

    hourly = load("hourly_profile")
    if hourly is not None:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Activité par heure")
            h = hourly.melt(id_vars="hour", value_vars=["posts_semaine", "posts_weekend"],
                            var_name="periode", value_name="tweets")
            h["periode"] = h.periode.map({"posts_semaine": "Semaine", "posts_weekend": "Week-end"})
            fig = px.bar(h, x="hour", y="tweets", color="periode", barmode="group",
                         color_discrete_sequence=SERIES[:2], labels={"hour": "Heure"})
            st.plotly_chart(style(fig), use_container_width=True)
        with c2:
            st.subheader("Ton selon l'heure")
            fig = px.line(hourly.sort_values("hour"), x="hour", y="pct_positif", markers=True,
                          color_discrete_sequence=[POS], labels={"hour": "Heure", "pct_positif": "% positif"})
            fig.update_traces(line_width=2, marker_size=8)
            fig.update_yaxes(ticksuffix=" %")
            st.plotly_chart(style(fig, legend=False), use_container_width=True)

    buzz = load("bad_buzz_days")
    if buzz is not None:
        st.subheader("Jours de « bad buzz » détectés dans l'historique")
        st.caption("Jours d'au moins 50 messages dont la part négative dépasse la moyenne de plus de "
                   "2 écarts-types. Ceux d'après le 17 juin reflètent le biais de collecte, pas un vrai bad buzz.")
        st.dataframe(buzz, hide_index=True, use_container_width=True)

# --------------------------------------------------------------------------- 2. hashtags
with tabs[1]:
    trend = load("trending_hashtags")
    top_daily = load("top_hashtags_daily")
    if trend is None or top_daily is None:
        missing("python run_sql.py")
    else:
        c1, c2 = st.columns([3, 2])
        with c1:
            st.subheader("Hashtags en tendance (croissance hebdomadaire)")
            week = st.selectbox("Semaine", sorted(trend.week.unique(), reverse=True))
            t = trend[trend.week == week].nsmallest(10, "rang_tendance").sort_values("croissance_pct")
            fig = px.bar(t, x="croissance_pct", y="hashtag", orientation="h",
                         color_discrete_sequence=[SERIES[1]],
                         hover_data={"nb_posts": True, "nb_semaine_prec": True},
                         labels={"croissance_pct": "Croissance (%)", "hashtag": ""})
            st.plotly_chart(style(fig, 380, legend=False), use_container_width=True)
            st.caption("Hashtags ayant au moins 10 tweets la semaine précédente.")
        with c2:
            st.subheader("Top du jour")
            days = sorted(top_daily.date.astype(str).unique())
            day = st.select_slider("Jour", days, value=days[-1])
            st.dataframe(top_daily[top_daily.date.astype(str) == day][["rang", "hashtag", "nb_posts"]],
                         hide_index=True, use_container_width=True)

# --------------------------------------------------------------------------- 3. utilisateurs
with tabs[2]:
    top_users = load("top_users")
    cited = load("most_cited_accounts")
    country = load("sentiment_theme_country")
    if top_users is None:
        missing("python run_sql.py")
    else:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Comptes les plus actifs")
            st.dataframe(top_users.drop(columns=["rang_activite"]), hide_index=True, use_container_width=True)
        with c2:
            st.subheader("Comptes les plus cités")
            if cited is not None:
                st.dataframe(cited[["username", "nb_mentions", "nb_retweets", "nb_comptes_distincts"]],
                             hide_index=True, use_container_width=True)
        if country is not None:
            st.subheader("Part de positifs par pays (données de pays simulées)")
            cty = country[(country.theme == "TOUS") | (country.theme == "other")]
            cty = cty[cty.country != "TOUS"].groupby("country", as_index=False).agg(
                nb_posts=("nb_posts", "sum"), pct_positif=("pct_positif", "mean")).sort_values("pct_positif")
            fig = px.bar(cty, x="pct_positif", y="country", orientation="h", color_discrete_sequence=[POS],
                         hover_data={"nb_posts": True}, labels={"pct_positif": "% positif", "country": ""})
            fig.update_xaxes(ticksuffix=" %")
            st.plotly_chart(style(fig, 360, legend=False), use_container_width=True)

# --------------------------------------------------------------------------- 4. modèles
with tabs[3]:
    topics = load("lda_topics")
    if models is None:
        missing("python run_ml.py")
    else:
        st.subheader("Comparaison des modèles (jeu de test)")
        m = models.melt(id_vars="model", value_vars=["accuracy", "f1", "auc"], var_name="metrique", value_name="score")
        m["metrique"] = m.metrique.map({"accuracy": "Accuracy", "f1": "F1", "auc": "AUC"})
        fig = px.bar(m, x="model", y="score", color="metrique", barmode="group",
                     color_discrete_sequence=SERIES[:3], labels={"model": ""})
        fig.update_yaxes(range=[0.5, 0.9])
        c1, c2 = st.columns([3, 2])
        with c1:
            st.plotly_chart(style(fig, 360), use_container_width=True)
            st.caption("Axe commençant à 0,5 (niveau du hasard pour deux classes équilibrées).")
        with c2:
            choice = st.selectbox("Matrice de confusion", models.model.tolist())
            r = models[models.model == choice].iloc[0]
            cm = pd.DataFrame([[r.tn, r.fp], [r.fn, r.tp]], index=["Réel négatif", "Réel positif"],
                              columns=["Prédit négatif", "Prédit positif"])
            fig = px.imshow(cm, text_auto=True, color_continuous_scale=["#cce3fd", "#0f4a96"], aspect="auto")
            fig.update_coloraxes(showscale=False)
            st.plotly_chart(style(fig, 300, legend=False), use_container_width=True)
        st.dataframe(models, hide_index=True, use_container_width=True)
    if topics is not None:
        st.subheader("Thèmes détectés par LDA")
        topics = topics.assign(mots=topics.top_terms.apply(", ".join))[["topic", "mots"]]
        st.dataframe(topics, hide_index=True, use_container_width=True)

# --------------------------------------------------------------------------- 5. graphe
with tabs[4]:
    infl = load("graph_influence")
    comm = load("graph_communities")
    mutual = load("graph_mutual_mentions")
    comp = load("graph_components")
    if infl is None:
        missing("python run_graph.py")
    else:
        if gsum is not None:
            g = gsum.iloc[0]
            c = st.columns(4)
            c[0].metric("Comptes reliés", f"{int(g.nb_comptes):,}".replace(",", " "))
            c[1].metric("Arêtes", f"{int(g.nb_aretes):,}".replace(",", " "))
            c[2].metric("Jamais cités", f"{int(g.jamais_cites):,}".replace(",", " "))
            if comp is not None:
                big = comp.sort_values("rang").iloc[0].taille
                c[3].metric("Plus grand réseau", f"{big / g.nb_comptes * 100:.0f} % des comptes")
        c1, c2 = st.columns([3, 2])
        with c1:
            st.subheader("Influence : PageRank vs nombre de citations")
            fig = px.scatter(infl, x="citations", y="pagerank", hover_name="username",
                             hover_data={"rang_pagerank": True, "rang_citations": True},
                             color_discrete_sequence=[SERIES[0]], log_x=True,
                             labels={"citations": "Citations (échelle log)", "pagerank": "PageRank"})
            fig.update_traces(marker=dict(size=10))
            # étiquettes : les 3 premiers + le plus grand écart PageRank / citations.
            # En axe log, Plotly attend la position des annotations en log10.
            labelled = pd.concat([infl.nsmallest(3, "rang_pagerank"),
                                  infl[infl.rang_pagerank <= 10].nlargest(1, "rang_citations")])
            for _, r in labelled.iterrows():
                fig.add_annotation(x=math.log10(max(r.citations, 1)), y=r.pagerank, text=r.username, showarrow=False,
                                   xshift=10, xanchor="left", font=dict(size=11))
            st.plotly_chart(style(fig, 400, legend=False), use_container_width=True)
            st.caption("Un compte peu cité mais cité par un compte influent (ex. karenkid, seul compte "
                       "mentionné par davidarchie) obtient un PageRank élevé.")
        with c2:
            st.subheader("Top 25 PageRank")
            st.dataframe(infl[["rang_pagerank", "username", "pagerank", "rang_citations"]],
                         hide_index=True, use_container_width=True, height=400)
        if comm is not None:
            st.subheader("Communautés (propagation de labels) et opinion dominante")
            cm = comm.sort_values("taille", ascending=True)
            fig = px.bar(cm, x="taille", y="comptes_centraux", orientation="h", color="opinion",
                         color_discrete_map={"positive": POS, "négative": NEG, "partagée": "#9c9c9c"},
                         hover_data={"pct_positif_moyen": True, "nb_posts": True},
                         labels={"taille": "Comptes", "comptes_centraux": ""})
            fig.update_yaxes(categoryorder="total ascending")     # trié par taille, pas par couleur
            st.plotly_chart(style(fig, 460), use_container_width=True)
            st.caption("Libellé = les 3 comptes les plus cités de la communauté. Opinion positive si ≥ 60 % "
                       "de tweets positifs, négative si ≤ 45 %, partagée entre les deux.")
        if mutual is not None:
            st.subheader("Comptes qui se mentionnent mutuellement (motif GraphFrames)")
            st.dataframe(mutual, hide_index=True, use_container_width=True)

# --------------------------------------------------------------------------- 6. temps réel
with tabs[5]:
    st.caption("Lancer `python run_streaming.py` dans un terminal ; cet onglet se met à jour toutes les 10 s.")

    @st.fragment(run_every="10s")
    def live():
        w = load_stream("sentiment_windows")
        if w is None or w.empty:
            st.info("Aucun flux pour l'instant.")
            return
        # mode update : une fenêtre est réécrite à chaque lot -> dernière version
        w = w.sort_values("batch_id").groupby("window_start", as_index=False).last().sort_values("window_start")
        posts = load_stream("scored_posts")
        c = st.columns(4)
        c[0].metric("Tweets reçus", f"{len(posts):,}".replace(",", " ") if posts is not None else "–")
        c[1].metric("Négatifs (dernière minute)", f"{w.pct_negatif.iloc[-1]:.1f} %")
        c[2].metric("Précision en direct", f"{w.precision_live.iloc[-1]:.1f} %")
        alerts = load_stream("alerts")
        n_alerts = alerts.window_start.nunique() if alerts is not None else 0
        c[3].metric("Alertes", n_alerts)
        if n_alerts:
            last = alerts.sort_values("detected_at").iloc[-1]
            st.error(f"⚠️ Bad buzz : {last.pct_negatif:.1f} % de messages négatifs dans la fenêtre de "
                     f"{pd.Timestamp(last.window_start):%H:%M} UTC ({int(last.nb_posts)} tweets)")
        c1, c2 = st.columns(2)
        with c1:
            fig = px.line(w, x="window_start", y="pct_negatif", markers=True, color_discrete_sequence=[NEG],
                          labels={"window_start": "Minute (UTC)", "pct_negatif": "% négatif"})
            fig.update_traces(line_width=2, marker_size=8)
            fig.update_yaxes(ticksuffix=" %")
            st.plotly_chart(style(fig, 300, legend=False), use_container_width=True)
        with c2:
            fig = px.bar(w, x="window_start", y="nb_posts", color_discrete_sequence=[SERIES[0]],
                         labels={"window_start": "Minute (UTC)", "nb_posts": "Tweets"})
            st.plotly_chart(style(fig, 300, legend=False), use_container_width=True)
        trends = load_stream("hashtag_trends")
        if trends is not None and not trends.empty:
            last_start = trends.window_start.max() - pd.Timedelta(minutes=9)
            cur = (trends[trends.window_start == last_start].sort_values("batch_id")
                   .groupby("hashtag", as_index=False).last().nlargest(10, "nb_posts"))
            st.subheader("Hashtags des 10 dernières minutes")
            st.dataframe(cur[["hashtag", "nb_posts"]], hide_index=True, use_container_width=True)

    live()
