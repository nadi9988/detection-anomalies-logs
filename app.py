from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import classification_report, confusion_matrix

DOSSIER = Path(__file__).parent
FEATURES = [f"E{i}" for i in range(1, 30)]

st.set_page_config(
    page_title="Détection d'anomalies dans les logs",
    page_icon="🔍",
    layout="wide",
)


@st.cache_resource
def charger_modeles():
    rf = joblib.load(DOSSIER / "modele_rf.joblib")
    iforest = joblib.load(DOSSIER / "modele_iforest.joblib")
    return rf, iforest


@st.cache_data
def charger_demo():
    return pd.read_csv(DOSSIER / "demo_hdfs.csv")


rf, iforest = charger_modeles()

# ------------------------------------------------------------------
# En-tête
# ------------------------------------------------------------------
st.title("🔍 Analyse des logs et détection des anomalies")
st.caption("Dataset HDFS (Loghub) · Random Forest (supervisé) et Isolation Forest (non supervisé)")

with st.expander("ℹ️ Comment ça marche ?"):
    st.markdown(
        """
        Chaque ligne représente un **bloc HDFS**. Les logs de ce bloc ont été transformés en
        **29 types d'événements (E1 à E29)** : la valeur de chaque colonne est le nombre de fois
        que l'événement apparaît dans le bloc.

        - **Random Forest** : apprend à partir d'exemples étiquetés (Normal / Anomaly).
        - **Isolation Forest** : n'utilise pas les labels, il isole les blocs qui diffèrent de la masse.
        - Le **seuil** (barre latérale) règle la sensibilité : plus il est bas, plus on détecte
          d'anomalies, mais plus il y a de fausses alertes.
        """
    )

# ------------------------------------------------------------------
# Barre latérale : données, modèle, seuil
# ------------------------------------------------------------------
st.sidebar.header("⚙️ Paramètres")

source = st.sidebar.radio("Données", ["Jeu de démonstration (HDFS)", "Importer un CSV"])

if source == "Importer un CSV":
    fichier = st.sidebar.file_uploader("CSV avec les colonnes E1 … E29", type="csv")
    if fichier is None:
        st.info("Importe un fichier CSV dans la barre latérale, ou choisis le jeu de démonstration.")
        st.stop()
    df = pd.read_csv(fichier)
else:
    df = charger_demo().copy()

manquantes = [c for c in FEATURES if c not in df.columns]
if manquantes:
    st.error("Colonnes manquantes dans le fichier : " + ", ".join(manquantes))
    st.stop()

df[FEATURES] = df[FEATURES].apply(pd.to_numeric, errors="coerce").fillna(0)
if "BlockId" not in df.columns:
    df.insert(0, "BlockId", [f"bloc_{i}" for i in range(len(df))])

choix = st.sidebar.radio(
    "Modèle", ["Random Forest (supervisé)", "Isolation Forest (non supervisé)"]
)

X = df[FEATURES]

if choix.startswith("Random"):
    score = rf.predict_proba(X)[:, 1]
    seuil = st.sidebar.slider("Seuil de probabilité d'anomalie", 0.05, 0.95, 0.50, 0.05)
    nom_score = "Probabilité d'anomalie"
else:
    score = -iforest.score_samples(X)
    defaut = float(-iforest.offset_)
    bas, haut = float(score.min()), float(score.max())
    defaut = min(max(defaut, bas), haut)
    seuil = st.sidebar.slider(
        "Seuil du score d'anomalie",
        min_value=bas,
        max_value=haut,
        value=defaut,
        step=max((haut - bas) / 200, 1e-4),
        format="%.3f",
    )
    nom_score = "Score d'anomalie"

df["score"] = score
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

onglet1, onglet2, onglet3 = st.tabs(["📋 Résultats", "📊 Évaluation", "🧩 Analyse des événements"])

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
        color_discrete_map={"Normal": "#2E86AB", "Anomalie": "#D1495B"},
        labels={"score": nom_score, "count": "Nombre de blocs"},
        title=f"Distribution du score ({choix})",
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Blocs signalés comme anomalies")
    anomalies = df[df["prediction"] == 1].sort_values("score", ascending=False)
    colonnes = ["BlockId", "score", "Résultat"] + (["Label"] if "Label" in df.columns else [])
    st.dataframe(anomalies[colonnes + FEATURES], use_container_width=True, height=350)

    st.download_button(
        "⬇️ Télécharger tous les résultats (CSV)",
        df.drop(columns=["prediction"]).to_csv(index=False).encode("utf-8"),
        file_name="resultats_detection.csv",
        mime="text/csv",
    )

# ------------------------------------------------------------------
# Onglet 2 : évaluation (si la colonne Label existe)
# ------------------------------------------------------------------
with onglet2:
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
        st.plotly_chart(fig_cm, use_container_width=True)

        rapport = classification_report(
            y_vrai,
            y_pred,
            labels=[0, 1],
            target_names=["Normal", "Anomalie"],
            output_dict=True,
            zero_division=0,
        )
        a = rapport["Anomalie"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Précision (anomalies)", f"{a['precision']:.3f}")
        m2.metric("Rappel (anomalies)", f"{a['recall']:.3f}")
        m3.metric("F1-score (anomalies)", f"{a['f1-score']:.3f}")

        st.caption(
            "Le **rappel** indique la part des vraies anomalies retrouvées ; "
            "la **précision** indique la part des alertes qui sont justifiées."
        )

# ------------------------------------------------------------------
# Onglet 3 : analyse des événements
# ------------------------------------------------------------------
with onglet3:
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
    fig_ev = px.bar(
        long,
        x="Événement",
        y="Occurrences moyennes",
        color="Résultat",
        barmode="group",
        color_discrete_map={"Normal": "#2E86AB", "Anomalie": "#D1495B"},
    )
    st.plotly_chart(fig_ev, use_container_width=True)

    st.subheader("Événements les plus importants (Random Forest)")
    importances = (
        pd.Series(rf.feature_importances_, index=FEATURES)
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )
    importances.columns = ["Événement", "Importance"]
    fig_imp = px.bar(importances, x="Importance", y="Événement", orientation="h")
    fig_imp.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig_imp, use_container_width=True)
