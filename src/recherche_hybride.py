"""Extension (niveau 3) : RAG avancé = recherche hybride (dense + BM25) puis reranking par un cross-encoder.

Motivation, d'après les mesures du niveau 2 : quand l'agent reformule lui-même sa requête, la bonne fiche sort moins
bien classée (Recall@5 de 92 % et MRR de 0,90 contre 100 % et 1,00 au niveau 1), et pour D12 le passage contenant la
limite d'âge n'est pas dans les 5 blocs envoyés au modèle.
- BM25 retrouve les mots exacts (CVEC, ALS, « Master 1 », montants) que la recherche dense peut manquer.
- La fusion des deux classements se fait par Reciprocal Rank Fusion (RRF), sans réglage de poids.
- Un cross-encoder multilingue relit ensuite chaque paire (question, passage) pour reclasser les 20 meilleurs candidats.
Tout tourne en local sur CPU : aucun token de LLM n'est consommé par la recherche.
"""
import re
import unicodedata

import numpy as np
from rank_bm25 import BM25Okapi

from src.rag_index import Index

MODELE_RERANK = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
K_CANDIDATS = 30   # candidats pris dans chaque classement (dense et BM25)
K_RERANK = 10      # candidats relus par le cross-encoder
RRF_K = 60

MOTS_VIDES = set("""a au aux avec ce ces dans de des du elle en est et il je la le les leur lui ma mais me mes
moi mon ne nos notre nous on ou par pas pour qu que qui sa se ses son sur ta te tes toi ton tu un une vos votre vous
y d l j s n c m t qu est-ce quel quelle quels quelles combien comment peut-on peut faut il""".split())

_index = _bm25 = _rerankeur = None


def tokeniser(texte: str) -> list[str]:
    texte = unicodedata.normalize("NFD", texte.lower())
    texte = "".join(c for c in texte if unicodedata.category(c) != "Mn")  # sans accents
    return [m for m in re.findall(r"[a-z0-9]+", texte) if m not in MOTS_VIDES and len(m) > 1]


def _charger():
    global _index, _bm25
    if _index is None:
        _index = Index()
        _bm25 = BM25Okapi([tokeniser(b["texte"]) for b in _index.blocs])
    return _index, _bm25


def rerankeur():
    global _rerankeur
    if _rerankeur is None:
        from sentence_transformers import CrossEncoder
        _rerankeur = CrossEncoder(MODELE_RERANK, max_length=512)
    return _rerankeur


def classement_dense(question: str, k: int) -> list[int]:
    index, _ = _charger()
    from src.rag_index import encoder
    q = encoder([question], "query: ")[0]
    return list(np.argsort(-(index.vecteurs @ q))[:k])


def classement_bm25(question: str, k: int) -> list[int]:
    _, bm25 = _charger()
    return list(np.argsort(-bm25.get_scores(tokeniser(question)))[:k])


def fusion_rrf(*classements: list[int]) -> list[int]:
    scores = {}
    for classement in classements:
        for rang, i in enumerate(classement, start=1):
            scores[i] = scores.get(i, 0) + 1 / (RRF_K + rang)
    return sorted(scores, key=lambda i: -scores[i])


def rechercher(question: str, k: int = 20, mode: str = "hybride_rerank", k_rerank: int = K_RERANK) -> list[dict]:
    """mode : "dense", "bm25", "hybride" ou "hybride_rerank" (niveau 3). k_rerank : candidats relus."""
    index, _ = _charger()
    if mode == "dense":
        ordre = classement_dense(question, k)
    elif mode == "bm25":
        ordre = classement_bm25(question, k)
    else:
        ordre = fusion_rrf(classement_dense(question, K_CANDIDATS), classement_bm25(question, K_CANDIDATS))
        if mode == "hybride_rerank":
            candidats = ordre[:k_rerank]
            scores = rerankeur().predict([(question, index.blocs[i]["texte"]) for i in candidats])
            ordre = [candidats[j] for j in np.argsort(-np.asarray(scores))] + ordre[k_rerank:]
    return [{**index.blocs[i], "score": None} for i in ordre[:k]]