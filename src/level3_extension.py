"""Niveau 3 : l'agent du niveau 2 avec le RAG avancé (recherche hybride dense + BM25, puis reranking).

Seule la recherche change : même prompt, mêmes outils, mêmes règles. La différence mesurée vient donc de la recherche.
"""
from src import level2_agent
from src.recherche_hybride import rechercher as recherche_hybride


def prechauffer():
    from src.recherche_hybride import _charger, rerankeur
    _charger()
    rerankeur()


def repondre(question: str, profil: dict | None = None, confirmer=None) -> dict:
    return level2_agent.repondre(question, profil, confirmer=confirmer, rechercher=recherche_hybride, niveau=3)