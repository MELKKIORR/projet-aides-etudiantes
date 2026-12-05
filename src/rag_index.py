"""Découpage du corpus, embeddings et recherche dense (niveau 1).

Choix (à justifier dans le rapport par les mesures) :
- Découpage par fiche puis par blocs de lignes d'environ 800 caractères avec 1 ligne de recouvrement.
  Les fiches service-public sont structurées en courtes sections : un bloc de cette taille garde
  une condition ou un montant avec son contexte, et le titre de la fiche est répété en tête de chaque bloc.
- Modèle d'embeddings : intfloat/multilingual-e5-small (multilingue, bon en français, assez léger pour un
  portable sans GPU). Il attend les préfixes « query: » et « passage: ».
- Recherche dense par similarité cosinus (vecteurs normalisés, produit scalaire avec numpy).
L'index est calculé une fois puis mis en cache dans data/index/ ; il est recalculé si le corpus change.
"""
import hashlib
import json
import re
from pathlib import Path

import numpy as np

RACINE = Path(__file__).resolve().parents[1]
CORPUS = RACINE / "data" / "corpus" / "corpus.jsonl"
DOSSIER_INDEX = RACINE / "data" / "index"
MODELE_EMBEDDINGS = "intfloat/multilingual-e5-small"
TAILLE_BLOC = 800
RECOUVREMENT_LIGNES = 1

_encodeur = None


def encodeur():
    """Charge le modèle d'embeddings une seule fois (téléchargé au premier lancement)."""
    global _encodeur
    if _encodeur is None:
        from sentence_transformers import SentenceTransformer
        _encodeur = SentenceTransformer(MODELE_EMBEDDINGS)
    return _encodeur


def encoder(textes: list[str], prefixe: str) -> np.ndarray:
    vecteurs = encodeur().encode([prefixe + t for t in textes], normalize_embeddings=True,
                                 batch_size=32, show_progress_bar=False)
    return np.asarray(vecteurs, dtype=np.float32)


def nettoyer_texte(texte: str) -> str:
    return texte.replace(": titleContent", "").replace(":titleContent", "")


def decouper(doc: dict) -> list[dict]:
    """Découpe une fiche en blocs de lignes d'environ TAILLE_BLOC caractères."""
    lignes = [l for l in nettoyer_texte(doc["texte"]).split("\n") if l.strip()]
    lignes = lignes[1:] if lignes and lignes[0] == doc["titre"] else lignes  # le titre est remis en tête de chaque bloc
    blocs, courant = [], []
    for ligne in lignes:
        courant.append(ligne)
        if sum(len(l) for l in courant) >= TAILLE_BLOC:
            blocs.append(courant)
            courant = courant[-RECOUVREMENT_LIGNES:] if RECOUVREMENT_LIGNES else []
    if courant and (not blocs or courant != blocs[-1][-len(courant):]):
        blocs.append(courant)
    return [{"fiche": doc["id"], "titre": doc["titre"], "url": doc["url"],
             "texte": doc["titre"] + "\n" + "\n".join(b)} for b in blocs]


def construire_blocs() -> list[dict]:
    docs = [json.loads(l) for l in CORPUS.read_text(encoding="utf-8").splitlines() if l.strip()]
    blocs, vus = [], set()
    for doc in docs:
        for b in decouper(doc):
            cle = re.sub(r"\s+", " ", b["texte"]).strip()
            if cle in vus:  # certaines fiches répètent le même texte (Île-de-France, province, outre-mer)
                continue
            vus.add(cle)
            b["id"] = f"{b['fiche']}#{len([x for x in blocs if x['fiche'] == b['fiche']])}"
            blocs.append(b)
    return blocs


class Index:
    def __init__(self):
        empreinte = hashlib.md5(CORPUS.read_bytes() + f"{MODELE_EMBEDDINGS}{TAILLE_BLOC}{RECOUVREMENT_LIGNES}".encode()).hexdigest()
        f_blocs, f_vect, f_emp = DOSSIER_INDEX / "blocs.json", DOSSIER_INDEX / "vecteurs.npy", DOSSIER_INDEX / "empreinte.txt"
        if f_emp.exists() and f_emp.read_text() == empreinte and f_blocs.exists() and f_vect.exists():
            self.blocs = json.loads(f_blocs.read_text(encoding="utf-8"))
            self.vecteurs = np.load(f_vect)
        else:
            print("Construction de l'index (une seule fois)...")
            self.blocs = construire_blocs()
            self.vecteurs = encoder([b["texte"] for b in self.blocs], "passage: ")
            DOSSIER_INDEX.mkdir(parents=True, exist_ok=True)
            f_blocs.write_text(json.dumps(self.blocs, ensure_ascii=False), encoding="utf-8")
            np.save(f_vect, self.vecteurs)
            f_emp.write_text(empreinte)
            print(f"Index construit : {len(self.blocs)} blocs.")

    def rechercher(self, question: str, k: int = 5) -> list[dict]:
        """Renvoie les k blocs les plus proches de la question, avec leur score cosinus."""
        q = encoder([question], "query: ")[0]
        scores = self.vecteurs @ q
        ordre = np.argsort(-scores)[:k]
        return [{**self.blocs[i], "score": round(float(scores[i]), 4)} for i in ordre]


def fiches_distinctes(blocs: list[dict], k: int = 5) -> list[str]:
    """Liste ordonnée des fiches distinctes parmi les blocs trouvés (pour Recall@5 et MRR au niveau fiche)."""
    fiches = []
    for b in blocs:
        if b["fiche"] not in fiches:
            fiches.append(b["fiche"])
    return fiches[:k]