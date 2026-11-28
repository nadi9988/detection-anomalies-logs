from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import classification_report, confusion_matrix

from analyse import explication_bloc, meilleur_seuil
from parseur import DESCRIPTIONS, ORDRE, identifier_evenement, message_de_ligne, parser_lignes

DOSSIER = Path(__file__).parent
FEATURES = ORDRE
LIBELLES = {e: f"{e} · {DESCRIPTIONS[e]}" for e in FEATURES}
COULEURS = {"Normal": "#2E86AB", "Anomalie": "#D1495B"}

st.set_page_config(
    page_title="Détection d'anomalies dans les logs",
    page_icon="🔍",
    layout="wide",
)


# ------------------------------------------------------------------
# Petits outils (compatibles avec les anciennes et nouvelles versions de Streamlit)
# ------------------------------------------------------------------
def afficher_graphique(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def afficher_tableau(df, **options):
    try:
        st.dataframe(df, width="stretch", **options)
    except TypeError:
        st.dataframe(df, use_container_width=True, **options)


@st.cache_resource
def charger_modeles():
    rf = joblib.load(DOSSIER / "modele_rf.joblib")
    iforest = joblib.load(DOSSIER / "modele_iforest.joblib")
    return rf, iforest


@st.cache_data
def charger_demo_matrice():
    return pd.read_csv(DOSSIER / "demo_hdfs.csv")


@st.cache_data
def charger_demo_logs():
    texte = (DOSSIER / "demo_logs.log").read_text(encoding="utf-8", errors="ignore")
    labels = pd.read_csv(DOSSIER / "demo_logs_labels.csv")
    return texte, labels


@st.cache_data(show_spinner="Analyse des logs en cours...")
def parser_texte(texte):
    return parser_lignes(texte.splitlines())


rf, iforest = charger_modeles()

# ------------------------------------------------------------------
# En-tête
# ------------------------------------------------------------------
st.title("🔍 Analyse des logs et détection des anomalies")
st.caption("Logs HDFS (Loghub) · Random Forest (supervisé) et Isolation Forest (non supervisé)")

with st.expander("ℹ️ Comment ça marche ?"):
    st.markdown(
        """
        **Chaîne de traitement :** logs bruts → *parsing* (chaque ligne est associée à un des
        **29 types d'événements E1 à E29**) → comptage des événements **par bloc HDFS** →
        modèle de détection → liste des blocs suspects, avec une **explication** pour chacun.

        - **Random Forest** : apprend à partir d'exemples étiquetés (Normal / Anomaly).
        - **Isolation Forest** : n'utilise pas les labels, il isole les blocs qui diffèrent de la masse.
        - Le **seuil** (barre latérale) règle la sensibilité : plus il est bas, plus on détecte
          d'anomalies, mais plus il y a de fausses alertes.
        """
    )

# ------------------------------------------------------------------
# Barre latérale : données
# ------------------------------------------------------------------
st.sidebar.header("⚙️ Paramètres")

type_donnees = st.sidebar.radio("Type de données", ["Logs bruts", "Matrice d'événements (CSV)"])

lignes_brutes = None
stats_parsing = None

if type_donnees == "Logs bruts":
    source = st.sidebar.radio(
        "Source des logs",
        ["Démonstration (logs HDFS)", "Importer un fichier .log", "Coller du texte"],
    )
    labels_externes = None
    if source.startswith("Démonstration"):
        texte, labels_externes = charger_demo_logs()
    elif source.startswith("Importer"):
        fichier = st.sidebar.file_uploader("Fichier de logs HDFS", type=["log", "txt"])
        if fichier is None:
            st.info("Importe un fichier de logs HDFS dans la barre latérale, ou choisis la démonstration.")
            st.stop()
        texte = fichier.getvalue().decode("utf-8", errors="ignore")
    else:
        texte = st.text_area(
            "Colle ici des lignes de logs HDFS",
            height=200,
            placeholder="081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_-1608999687919862906 src: ...",
        )
        if not texte.strip():
            st.info("Colle quelques lignes de logs HDFS ci-dessus pour lancer l'analyse.")
            st.stop()

    df, stats_parsing = parser_texte(texte)
    if stats_parsing["blocs"] == 0:
        st.error("Aucune ligne de log HDFS reconnue (il faut des lignes contenant des identifiants blk_...).")
        st.stop()
    lignes_brutes = texte.splitlines()
    df = df.copy()
    if labels_externes is not None:
        df = df.merge(labels_externes[["BlockId", "Label"]], on="BlockId", how="left")
else:
    source = st.sidebar.radio("Source", ["Jeu de démonstration (HDFS)", "Importer un CSV"])
    if source == "Importer un CSV":
        fichier = st.sidebar.file_uploader("CSV avec les colonnes E1 … E29", type="csv")
        if fichier is None:
            st.info("Importe un fichier CSV dans la barre latérale, ou choisis le jeu de démonstration.")
            st.stop()
        df = pd.read_csv(fichier)
    else:
        df = charger_demo_matrice().copy()
    manquantes = [c for c in FEATURES if c not in df.columns]
    if manquantes:
        st.error("Colonnes manquantes dans le fichier : " + ", ".join(manquantes))
        st.stop()
    df[FEATURES] = df[FEATURES].apply(pd.to_numeric, errors="coerce").fillna(0)
    if "BlockId" not in df.columns:
        df.insert(0, "BlockId", [f"bloc_{i}" for i in range(len(df))])

if stats_parsing:
    with st.expander("📄 Résumé du parsing"):
        a, b, c, d = st.columns(4)
        a.metric("Lignes lues", stats_parsing["lignes"])
        b.metric("Lignes reconnues", stats_parsing["lignes_reconnues"])
        c.metric("Lignes ignorées", stats_parsing["lignes_ignorees"])
        d.metric("Blocs trouvés", stats_parsing["blocs"])

# ------------------------------------------------------------------
# Barre latérale : modèle et seuil
# ------------------------------------------------------------------
choix = st.sidebar.radio(
    "Modèle", ["Random Forest (supervisé)", "Isolation Forest (non supervisé)"]
)

X = df[FEATURES]

if choix.startswith("Random"):
    score = rf.predict_proba(X)[:, 1]
    cle, bas, haut, defaut, pas, fmt = "seuil_rf", 0.05, 0.95, 0.50, 0.05, "%.2f"
    nom_score = "Probabilité d'anomalie"
    texte_seuil = "Seuil de probabilité d'anomalie"
else:
    score = -iforest.score_samples(X)
    bas, haut = float(score.min()), float(score.max())
    if haut - bas < 1e-6:
        haut = bas + 1e-3
    defaut = min(max(float(-iforest.offset_), bas), haut)
    pas = (haut - bas) / 200
    cle, fmt = "seuil_if", "%.3f"
    nom_score = "Score d'anomalie"
    texte_seuil = "Seuil du score d'anomalie"

df["score"] = score

if cle not in st.session_state or not (bas <= st.session_state[cle] <= haut):
    st.session_state[cle] = defaut

seuil = st.sidebar.slider(
    texte_seuil, min_value=bas, max_value=haut, step=pas, key=cle, format=fmt
)

# Bouton « meilleur F1 » (uniquement si on connait les vrais labels)
if "Label" in df.columns:
    y_vrai_global = (df["Label"].astype(str).str.lower() == "anomaly").astype(int)
    optimum = meilleur_seuil(y_vrai_global, score)
    if optimum is not None:
        t_opt, f1_opt = optimum
        valeur_calee = bas + round((t_opt - bas) / pas) * pas
        valeur_calee = min(max(valeur_calee, bas), haut)

        def regler_seuil(cle=cle, valeur=valeur_calee):
            st.session_state[cle] = valeur

        st.sidebar.button(
            f"🎯 Régler sur le meilleur F1 ({f1_opt:.3f})",
            on_click=regler_seuil,
        )

df["prediction"] = (score >= seuil).astype(int)
df["Résultat"] = df["prediction"].map({0: "Normal", 1: "Anomalie"})

# ------------------------------------------------------------------
# Indicateurs
# ------------------------------------------------------------------
n_total = len(df)
n_anom = int(df["prediction"].sum())

c1, c2, c3 = st.columns(3)
c1.metric("Blocs analysés", f"{n_total:,}".replace(",", " "))
c2.metric("Anomalies détectées", f"{n_anom:,}".replace(",", " "))
c3.metric("Taux d'anomalies", f"{100 * n_anom / max(n_total, 1):.1f} %")

onglet1, onglet2, onglet3, onglet4 = st.tabs(
    ["📋 Résultats", "🔎 Explication d'un bloc", "📊 Évaluation", "🧩 Événements"]
)

# ------------------------------------------------------------------
# Onglet 1 : résultats
# ------------------------------------------------------------------
with onglet1:
    fig = px.histogram(
        df,
        x="score",
        color="Résultat",
        nbins=50,
        barmode="overlay",
        opacity=0.75,
        color_discrete_map=COULEURS,
        labels={"score": nom_score, "count": "Nombre de blocs"},
        title=f"Distribution du score ({choix})",
    )
    afficher_graphique(fig)

    st.subheader("Blocs signalés comme anomalies")
    anomalies = df[df["prediction"] == 1].sort_values("score", ascending=False)
    colonnes = ["BlockId", "score", "Résultat"] + (["Label"] if "Label" in df.columns else [])
    afficher_tableau(anomalies[colonnes], height=350)

    st.download_button(
        "⬇️ Télécharger tous les résultats (CSV)",
        df.drop(columns=["prediction"]).to_csv(index=False).encode("utf-8"),
        file_name="resultats_detection.csv",
        mime="text/csv",
    )

# ------------------------------------------------------------------
# Onglet 2 : explication d'un bloc
# ------------------------------------------------------------------
with onglet2:
    st.write(
        "Choisis un bloc pour voir **pourquoi** il est suspect : on compare le nombre de chaque "
        "événement dans ce bloc à la moyenne des blocs classés « Normal »."
    )
    candidats = df.sort_values("score", ascending=False).head(300)
    scores_candidats = dict(zip(candidats["BlockId"], candidats["score"]))
    bloc = st.selectbox(
        "Bloc (du plus suspect au moins suspect)",
        list(scores_candidats.keys()),
        format_func=lambda b: f"{b}  (score {scores_candidats[b]:.3f})",
    )

    ligne_bloc = df[df["BlockId"] == bloc].iloc[0]
    m1, m2, m3 = st.columns(3)
    m1.metric(nom_score, f"{ligne_bloc['score']:.3f}")
    m2.metric("Classé par le modèle", ligne_bloc["Résultat"])
    m3.metric("Vrai label", str(ligne_bloc["Label"]) if "Label" in df.columns else "inconnu")

    expl = explication_bloc(df, bloc, FEATURES, DESCRIPTIONS, df["prediction"] == 0)
    haut_expl = expl.head(8).copy()
    haut_expl["Libellé"] = haut_expl["Événement"].map(LIBELLES)
    fig_expl = px.bar(
        haut_expl,
        x="Écart normalisé",
        y="Libellé",
        orientation="h",
        title="Événements les plus atypiques dans ce bloc",
        labels={"Écart normalisé": "Écart par rapport à la normale (en écarts-types)"},
    )
    fig_expl.update_layout(yaxis={"categoryorder": "total ascending", "title": ""})
    afficher_graphique(fig_expl)
    afficher_tableau(expl.head(10))

    if lignes_brutes is not None:
        st.subheader("Logs bruts de ce bloc")
        lignes_du_bloc = [l.strip() for l in lignes_brutes if bloc in l][:300]
        lignes_tableau = []
        for l in lignes_du_bloc:
            eid = identifier_evenement(message_de_ligne(l))
            jetons = l.split()
            lignes_tableau.append(
                {
                    "Date / heure": " ".join(jetons[:2]),
                    "Événement": eid or "?",
                    "Description": DESCRIPTIONS.get(eid, "Non reconnu"),
                    "Ligne brute": l,
                }
            )
        st.caption(f"{len(lignes_du_bloc)} lignes (300 maximum affichées).")
        afficher_tableau(pd.DataFrame(lignes_tableau), height=300)

# ------------------------------------------------------------------
# Onglet 3 : évaluation (si on connait les vrais labels)
# ------------------------------------------------------------------
with onglet3:
    if "Label" not in df.columns:
        st.info("Pas de colonne **Label** dans les données : l'évaluation n'est pas possible.")
    else:
        y_vrai = (df["Label"].astype(str).str.lower() == "anomaly").astype(int)
        y_pred = df["prediction"]

        cm = confusion_matrix(y_vrai, y_pred, labels=[0, 1])
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["Prédit Normal", "Prédit Anomalie"],
            y=["Réel Normal", "Réel Anomalie"],
            color_continuous_scale="Blues",
            title="Matrice de confusion",
        )
        afficher_graphique(fig_cm)

        rapport = classification_report(
            y_vrai,
            y_pred,
            labels=[0, 1],
            target_names=["Normal", "Anomalie"],
            output_dict=True,
            zero_division=0,
        )
        a = rapport["Anomalie"]
        e1, e2, e3 = st.columns(3)
        e1.metric("Précision (anomalies)", f"{a['precision']:.3f}")
        e2.metric("Rappel (anomalies)", f"{a['recall']:.3f}")
        e3.metric("F1-score (anomalies)", f"{a['f1-score']:.3f}")

        st.caption(
            "Le **rappel** indique la part des vraies anomalies retrouvées ; "
            "la **précision** indique la part des alertes qui sont justifiées."
        )

# ------------------------------------------------------------------
# Onglet 4 : événements
# ------------------------------------------------------------------
with onglet4:
    st.subheader("Événements moyens : blocs normaux vs anomalies détectées")
    moyennes = df.groupby("Résultat")[FEATURES].mean().T.reset_index()
    moyennes = moyennes.rename(columns={"index": "Événement"})
    colonnes_valeurs = [c for c in ["Normal", "Anomalie"] if c in moyennes.columns]
    long = moyennes.melt(
        id_vars="Événement",
        value_vars=colonnes_valeurs,
        var_name="Résultat",
        value_name="Occurrences moyennes",
    )
    long["Événement"] = long["Événement"].map(LIBELLES)
    fig_ev = px.bar(
        long,
        x="Occurrences moyennes",
        y="Événement",
        color="Résultat",
        barmode="group",
        orientation="h",
        height=800,
        color_discrete_map=COULEURS,
    )
    fig_ev.update_layout(yaxis={"categoryorder": "array", "categoryarray": [LIBELLES[e] for e in reversed(FEATURES)]})
    afficher_graphique(fig_ev)

    st.subheader("Événements les plus importants (Random Forest)")
    importances = (
        pd.Series(rf.feature_importances_, index=FEATURES)
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )
    importances.columns = ["Événement", "Importance"]
    importances["Événement"] = importances["Événement"].map(LIBELLES)
    fig_imp = px.bar(importances, x="Importance", y="Événement", orientation="h")
    fig_imp.update_layout(yaxis={"categoryorder": "total ascending"})
    afficher_graphique(fig_imp)

    with st.expander("📖 Les 29 types d'événements HDFS"):
        afficher_tableau(
            pd.DataFrame({"Événement": FEATURES, "Description": [DESCRIPTIONS[e] for e in FEATURES]})
        )
