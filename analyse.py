"""Fonctions d'analyse utilisees par l'application (sans Streamlit)."""

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve


def meilleur_seuil(y_vrai, score):
    """Retourne (seuil, f1) qui maximise le F1 de la classe anomalie, ou None
    si les labels ne contiennent qu'une seule classe."""
    y = np.asarray(y_vrai).astype(int)
    if y.min() == y.max():
        return None
    precision, rappel, seuils = precision_recall_curve(y, score)
    precision, rappel = precision[:-1], rappel[:-1]
    f1 = 2 * precision * rappel / np.maximum(precision + rappel, 1e-12)
    i = int(np.argmax(f1))
    return float(seuils[i]), float(f1[i])


def explication_bloc(df, block_id, features, descriptions, masque_normal):
    """Compare un bloc a la moyenne des blocs normaux, evenement par evenement.

    Retourne un tableau trie du plus atypique au moins atypique.
    """
    ref = df[masque_normal] if int(masque_normal.sum()) >= 3 else df
    moyenne = ref[features].mean()
    ecart_type = ref[features].std().fillna(0)
    ligne = df.loc[df["BlockId"] == block_id, features].iloc[0]

    tableau = pd.DataFrame(
        {
            "Événement": features,
            "Description": [descriptions[f] for f in features],
            "Dans ce bloc": ligne.values.astype(int),
            "Moyenne (blocs normaux)": moyenne.values.round(2),
        }
    )
    tableau["Écart"] = (tableau["Dans ce bloc"] - tableau["Moyenne (blocs normaux)"]).round(2)
    tableau["Écart normalisé"] = (tableau["Écart"] / (ecart_type.values + 1)).round(2)
    ordre = tableau["Écart normalisé"].abs().sort_values(ascending=False).index
    return tableau.reindex(ordre).reset_index(drop=True)
