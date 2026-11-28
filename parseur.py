"""Parsing des logs bruts HDFS : ligne de log -> type d'evenement (E1..E29) -> matrice par bloc."""

import re
from collections import defaultdict

import pandas as pd

# Les 29 templates HDFS (fichier HDFS.log_templates.csv). [*] = partie variable.
TEMPLATES = {
    "E1": "[*]Adding an already existing block[*]",
    "E2": "[*]Verification succeeded for[*]",
    "E3": "[*]Served block[*]to[*]",
    "E4": "[*]Got exception while serving[*]to[*]",
    "E5": "[*]Receiving block[*]src:[*]dest:[*]",
    "E6": "[*]Received block[*]src:[*]dest:[*]of size[*]",
    "E7": "[*]writeBlock[*]received exception[*]",
    "E8": "[*]PacketResponder[*]for block[*]Interrupted[*]",
    "E9": "[*]Received block[*]of size[*]from[*]",
    "E10": "[*]PacketResponder[*]Exception[*]",
    "E11": "[*]PacketResponder[*]for block[*]terminating[*]",
    "E12": "[*]:Exception writing block[*]to mirror[*]",
    "E13": "[*]Receiving empty packet for block[*]",
    "E14": "[*]Exception in receiveBlock for block[*]",
    "E15": "[*]Changing block file offset of block[*]from[*]to[*]meta file offset to[*]",
    "E16": "[*]:Transmitted block[*]to[*]",
    "E17": "[*]:Failed to transfer[*]to[*]got[*]",
    "E18": "[*]Starting thread to transfer block[*]to[*]",
    "E19": "[*]Reopen Block[*]",
    "E20": "[*]Unexpected error trying to delete block[*]BlockInfo not found in volumeMap[*]",
    "E21": "[*]Deleting block[*]file[*]",
    "E22": "[*]BLOCK* NameSystem[*]allocateBlock:[*]",
    "E23": "[*]BLOCK* NameSystem[*]delete:[*]is added to invalidSet of[*]",
    "E24": "[*]BLOCK* Removing block[*]from neededReplications as it does not belong to any file[*]",
    "E25": "[*]BLOCK* ask[*]to replicate[*]to[*]",
    "E26": "[*]BLOCK* NameSystem[*]addStoredBlock: blockMap updated:[*]is added to[*]size[*]",
    "E27": "[*]BLOCK* NameSystem[*]addStoredBlock: Redundant addStoredBlock request received for[*]on[*]size[*]",
    "E28": "[*]BLOCK* NameSystem[*]addStoredBlock: addStoredBlock request received for[*]on[*]size[*]But it does not belong to any file[*]",
    "E29": "[*]PendingReplicationMonitor timed out block[*]",
}

# Descriptions lisibles (pour l'interface)
DESCRIPTIONS = {
    "E1": "Ajout d'un bloc déjà existant",
    "E2": "Vérification réussie",
    "E3": "Bloc servi à un client",
    "E4": "Exception pendant l'envoi d'un bloc",
    "E5": "Début de réception d'un bloc",
    "E6": "Bloc reçu (source, destination, taille)",
    "E7": "Exception dans writeBlock",
    "E8": "PacketResponder interrompu",
    "E9": "Bloc reçu (taille et origine)",
    "E10": "Exception dans un PacketResponder",
    "E11": "PacketResponder terminé",
    "E12": "Exception d'écriture vers le miroir",
    "E13": "Réception d'un paquet vide",
    "E14": "Exception dans receiveBlock",
    "E15": "Changement de décalage dans le fichier du bloc",
    "E16": "Bloc transmis à un autre nœud",
    "E17": "Échec du transfert d'un bloc",
    "E18": "Démarrage d'un transfert de bloc",
    "E19": "Réouverture d'un bloc",
    "E20": "Erreur de suppression : bloc introuvable (BlockInfo not found)",
    "E21": "Suppression d'un fichier de bloc",
    "E22": "Allocation d'un bloc par le NameNode",
    "E23": "Bloc ajouté à la liste d'invalidation (suppression)",
    "E24": "Bloc retiré de la réplication (n'appartient à aucun fichier)",
    "E25": "Demande de réplication d'un bloc",
    "E26": "Bloc stocké ajouté (blockMap mise à jour)",
    "E27": "Demande addStoredBlock redondante",
    "E28": "addStoredBlock pour un bloc sans fichier",
    "E29": "Délai dépassé pour la réplication en attente",
}

ORDRE = [f"E{i}" for i in range(1, 30)]

_BLOC = re.compile(r"blk_-?\d+")


def _vers_regex(template):
    morceaux = [re.escape(p) for p in template.split("[*]")]
    return re.compile(".*".join(morceaux), re.DOTALL)


_MOTIFS = [(eid, _vers_regex(tpl)) for eid, tpl in TEMPLATES.items()]


def message_de_ligne(ligne):
    """Retourne la partie message d'une ligne : '081109 203518 143 INFO composant: message'."""
    ligne = ligne.strip()
    if ": " in ligne:
        return ligne.split(": ", 1)[1]
    return ligne


def identifier_evenement(message):
    """Retourne 'E1'..'E29', ou None si aucun template ne correspond."""
    for eid, motif in _MOTIFS:
        if motif.search(message):
            return eid
    return None


def parser_lignes(lignes):
    """Transforme des lignes de logs en matrice (un bloc par ligne, colonnes E1..E29).

    Retourne (DataFrame, stats). Chaque ligne de log est comptee pour chaque
    bloc (blk_...) qu'elle mentionne.
    """
    comptes = defaultdict(lambda: defaultdict(int))
    total = 0
    reconnues = 0
    for ligne in lignes:
        ligne = ligne.strip()
        if not ligne:
            continue
        total += 1
        eid = identifier_evenement(message_de_ligne(ligne))
        if eid is None:
            continue
        blocs = set(_BLOC.findall(ligne))
        if not blocs:
            continue
        reconnues += 1
        for blk in blocs:
            comptes[blk][eid] += 1

    if comptes:
        df = pd.DataFrame.from_dict({b: dict(c) for b, c in comptes.items()}, orient="index")
    else:
        df = pd.DataFrame(columns=ORDRE)
    df = df.reindex(columns=ORDRE).fillna(0).astype(int)
    df.index.name = "BlockId"
    df = df.reset_index()

    stats = {
        "lignes": total,
        "lignes_reconnues": reconnues,
        "lignes_ignorees": total - reconnues,
        "blocs": len(df),
    }
    return df, stats
