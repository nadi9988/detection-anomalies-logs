"""Page « Pipeline Big Data » : résultats du traitement Hadoop (HDFS) + PySpark.

Cette page est indépendante de app.py : elle lit uniquement les figures et tableaux
du dossier pipeline_bigdata/ (produits par les scripts Spark du projet).
"""

from pathlib import Path

import pandas as pd
import streamlit as st

DOSSIER = Path(__file__).resolve().parent.parent / "pipeline_bigdata"

st.set_page_config(page_title="Pipeline Big Data", page_icon="🗄️", layout="wide")


# ------------------------------------------------------------------
# Petits outils (compatibles avec les anciennes et nouvelles versions de Streamlit)
# ------------------------------------------------------------------
def afficher_tableau(df, **options):
    try:
        st.dataframe(df, width="stretch", **options)
    except Exception:
        st.dataframe(df, use_container_width=True, **options)


def image(nom, legende):
    chemin = DOSSIER / nom
    if not chemin.exists():
        st.warning(f"Figure manquante : pipeline_bigdata/{nom}")
        return
    try:
        st.image(str(chemin), caption=legende, width="stretch")
    except Exception:
        st.image(str(chemin), caption=legende, use_container_width=True)


def lire_csv(nom, **options):
    chemin = DOSSIER / nom
    if not chemin.exists():
        st.warning(f"Fichier manquant : pipeline_bigdata/{nom}")
        return None
    return pd.read_csv(chemin, **options)


def espace(n):
    return f"{n:,}".replace(",", " ")


# ------------------------------------------------------------------
# En-tête
# ------------------------------------------------------------------
st.title("🗄️ Pipeline Big Data : Hadoop + PySpark")
st.caption(
    "Traitement à grande échelle des logs HDFS (Loghub) : stockage dans HDFS, parsing et "
    "agrégation avec PySpark, validation et modèle MLlib."
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Lignes de logs traitées", espace(11175629))
c2.metric("Blocs HDFS", espace(575061))
c3.metric("Anomalies (étiquetées)", f"{espace(16838)} (2,93 %)")
c4.metric("Écart avec la matrice officielle", "0 bloc")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["🧭 Flux de traitement", "📄 Parsing", "📊 Analyse exploratoire", "🌲 Modèle Spark MLlib", "✅ Validation"]
)

# ------------------------------------------------------------------
# Onglet 1 : flux
# ------------------------------------------------------------------
with tab1:
    st.subheader("Du fichier brut à l'application")
    st.graphviz_chart(
        """
        digraph {
            rankdir=LR;
            node [shape=box, style="rounded,filled", fillcolor="#EAF2F8", color="#2E86AB", fontname="Helvetica"];
            edge [color="#555555"];
            logs  [label="Logs bruts\\nHDFS.log (1,5 Go)\\n11 175 629 lignes"];
            hdfs  [label="Ingestion\\nHDFS (Hadoop 3.3.6)"];
            spark [label="Traitement\\nPySpark 3.5.1\\nparsing + 29 événements"];
            mat   [label="Matrice\\nbloc × événement\\n575 061 × 29"];
            ml    [label="Modèles\\nMLlib / scikit-learn"];
            app   [label="Visualisation\\nStreamlit"];
            logs -> hdfs -> spark -> mat -> ml -> app;
        }
        """
    )

    g1, g2 = st.columns(2)
    with g1:
        st.markdown(
            """
            **Environnement**
            - Windows + WSL2 (Ubuntu), 16 Go de RAM
            - Hadoop 3.3.6 en mode pseudo-distribué (HDFS)
            - Spark 3.5.1 (PySpark) en mode local, Python 3.12
            - Java 11

            **Étapes**
            1. **Ingestion** : `HDFS.log` et les fichiers prétraités sont envoyés dans HDFS.
            2. **Parsing** : date, heure, niveau, composant, message et identifiants `blk_...`.
            3. **Événements** : chaque ligne est associée à l'un des 29 types E1 à E29.
            4. **Matrice** : comptage des événements par bloc, comparée à la matrice officielle.
            5. **Analyse et modèle** : statistiques, graphiques, Random Forest MLlib.
            """
        )
    with g2:
        st.markdown("**Organisation des données dans HDFS**")
        st.code(
            "/logs/hdfs/\n"
            "├── HDFS.log                  (1,5 Go)\n"
            "├── preprocessed/\n"
            "│   ├── anomaly_label.csv\n"
            "│   ├── Event_occurrence_matrix.csv\n"
            "│   └── HDFS.log_templates.csv\n"
            "├── parsed_blocks/            (Parquet : une ligne par bloc et par log)\n"
            "├── events_blocks/            (Parquet : événement de chaque ligne)\n"
            "├── event_matrix_spark/       (Parquet : matrice bloc × événement)\n"
            "└── model_rf_mllib/           (modèle Random Forest MLlib)",
            language="text",
        )

# ------------------------------------------------------------------
# Onglet 2 : parsing
# ------------------------------------------------------------------
with tab2:
    st.subheader("Parsing des 11 175 629 lignes")
    st.markdown(
        "Une ligne brute a la forme `date heure pid niveau composant: message`. "
        "PySpark extrait chaque champ par expression régulière, puis repère les identifiants "
        "de blocs (`blk_...`). Une ligne qui cite plusieurs blocs est comptée pour chacun, "
        "**une seule fois par bloc**."
    )
    q1, q2, q3 = st.columns(3)
    q1.metric("Lignes non reconnues", "0")
    q2.metric("Lignes sans identifiant de bloc", "0")
    q3.metric("Blocs distincts trouvés", f"{espace(575061)} (référence : 575 061)")

    a, b = st.columns(2)
    with a:
        image("1_logs_par_niveau.png", "Logs par niveau de gravité (96,75 % INFO, 3,25 % WARN)")
    with b:
        image("2_logs_par_composant.png", "Logs par composant")
    image("3_logs_par_heure.png", "Volume de logs par heure (du 09/11/2008 20h au 11/11/2008 11h)")

    niveaux = lire_csv("logs_par_niveau.csv")
    composants = lire_csv("logs_par_composant.csv")
    t1, t2 = st.columns(2)
    if niveaux is not None:
        t1.markdown("**Logs par niveau**")
        with t1:
            afficher_tableau(niveaux, hide_index=True)
    if composants is not None:
        t2.markdown("**Logs par composant**")
        with t2:
            afficher_tableau(composants, hide_index=True)

# ------------------------------------------------------------------
# Onglet 3 : analyse exploratoire
# ------------------------------------------------------------------
with tab3:
    st.subheader("Ce qui distingue les blocs normaux des anomalies")
    st.markdown(
        "Un bloc normal produit en moyenne **19,5 logs** (écart-type 4,8, minimum 13). Les anomalies sont "
        "beaucoup plus dispersées (écart-type 12,4, minimum 2) : un quart d'entre elles ont 4 logs ou moins. "
        "Les événements de confirmation E9, E11 et E26 apparaissent environ 3 fois dans un bloc normal "
        "(trois réplicas), contre 1,9 à 2,4 fois pour les anomalies. L'erreur E20 est pratiquement absente "
        "des blocs normaux. Ces écarts décrivent les classes, sans prouver une relation de cause à effet."
    )
    a, b = st.columns(2)
    with a:
        image("5_repartition_classes.png", "Répartition des blocs")
    with b:
        image("7_logs_par_bloc.png", "Nombre de logs par bloc selon la classe")
    image("6_evenements_moyens_par_classe.png", "Événements moyens par bloc : normaux vs anomalies")
    image("4_lignes_par_evenement.png", "Lignes par type d'événement (échelle logarithmique)")

    moyennes = lire_csv("tableau_evenements_moyens.csv", index_col=0)
    stats_bloc = lire_csv("tableau_logs_par_bloc.csv", index_col=0)
    t1, t2 = st.columns(2)
    if moyennes is not None and {"Normal", "Anomaly"}.issubset(moyennes.columns):
        ecart = (moyennes["Anomaly"] - moyennes["Normal"]).abs().sort_values(ascending=False).head(8).index
        t1.markdown("**8 événements les plus différents (occurrences moyennes par bloc)**")
        with t1:
            afficher_tableau(moyennes.loc[ecart, ["Normal", "Anomaly"]].rename(columns={"Anomaly": "Anomalie"}))
    if stats_bloc is not None:
        t2.markdown("**Nombre de logs par bloc, par classe**")
        with t2:
            afficher_tableau(stats_bloc)

# ------------------------------------------------------------------
# Onglet 4 : modèle MLlib
# ------------------------------------------------------------------
with tab4:
    st.subheader("Random Forest Spark MLlib")
    st.markdown(
        "50 arbres, profondeur maximale 15, au moins 5 blocs par feuille, classes pondérées. "
        "Entraîné sur la matrice calculée par Spark (460 251 blocs, dont 13 453 anomalies) et évalué sur "
        "114 810 blocs de test (3 385 anomalies). Seules les colonnes E1 à E29 servent de variables."
    )
    res = lire_csv("resultats_mllib.csv")
    if res is not None:
        r = res.iloc[0]
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("Précision", f"{r['precision']:.3f}")
        m2.metric("Rappel", f"{r['rappel']:.4f}")
        m3.metric("F1-score", f"{r['f1']:.3f}")
        m4.metric("AUC ROC", f"{r['auc']:.3f}")
        m5.metric("AP", f"{r['ap']:.3f}")

        st.markdown("**Comparaison avec le modèle scikit-learn du projet**")
        comparaison = pd.DataFrame(
            {
                "Modèle": ["Random Forest scikit-learn", "Random Forest Spark MLlib"],
                "Précision": [0.981, round(float(r["precision"]), 3)],
                "Rappel": [0.999, round(float(r["rappel"]), 4)],
                "F1": [0.990, round(float(r["f1"]), 3)],
                "Fausses alertes": [64, int(r["FP"])],
                "Anomalies manquées": [2, int(r["FN"])],
            }
        )
        afficher_tableau(comparaison, hide_index=True)
        st.caption(
            "Les deux découpages ne sont pas strictement identiques (115 013 blocs de test pour "
            "scikit-learn, 114 810 pour Spark) : la comparaison est indicative."
        )

    a, b = st.columns(2)
    with a:
        image("8_matrice_confusion_mllib.png", "Matrice de confusion (jeu de test)")
    with b:
        image("9_importance_evenements_mllib.png", "10 événements les plus importants")
    importance = lire_csv("importance_evenements.csv", index_col=0)
    if importance is not None:
        with st.expander("Importance de tous les événements"):
            afficher_tableau(importance.round(4))
    st.info(
        "HDFS est un benchmark relativement facile : les anomalies y sont très marquées dans les comptages "
        "d'événements. Ces scores ne se transposent pas automatiquement à d'autres systèmes."
    )

# ------------------------------------------------------------------
# Onglet 5 : validation
# ------------------------------------------------------------------
with tab5:
    st.subheader("Validation du traitement Spark")
    st.markdown(
        "La matrice bloc × événement calculée par Spark sur les **11 175 629 lignes** a été comparée à la "
        "matrice officielle du dataset (`Event_occurrence_matrix.csv`) : "
        "**575 061 blocs en commun, 0 bloc avec un écart**, sur les 29 événements."
    )
    st.markdown("**Un bug détecté grâce à cette comparaison**")
    st.markdown(
        "Une première version comptait deux fois les lignes qui citent le même bloc deux fois "
        "(par exemple `Deleting block blk_X file /…/blk_X`, événement E21). La comparaison a révélé "
        "un écart de 466 647 blocs, concentré sur E21 et E7. Le correctif consiste à dédoublonner les "
        "identifiants de blocs de chaque ligne avant de les compter."
    )
    afficher_tableau(
        pd.DataFrame(
            {
                "Version": ["Avant correction", "Après correction", "Matrice officielle"],
                "Lignes classées E21": [espace(2804094), espace(1402047), espace(1402047)],
                "Blocs avec écart": [espace(466647), "0", "–"],
            }
        ),
        hide_index=True,
    )
    evts = lire_csv("evenements_comptes.csv")
    if evts is not None:
        with st.expander("Nombre de lignes par type d'événement (E1 à E29)"):
            afficher_tableau(evts, hide_index=True)
