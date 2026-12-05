"""Niveau 1 : RAG. Recherche des passages utiles dans les fiches service-public, réponse qui cite ses sources,
abstention si les passages ne contiennent pas la réponse."""
import re
import time

from src.llm import appeler_llm
from src.rag_index import Index, fiches_distinctes

K_BLOCS = 5          # nombre de blocs envoyés au LLM
K_RECHERCHE = 20     # blocs récupérés pour classer les fiches (Recall@5 au niveau fiche)
PHRASE_ABSTENTION = "Je ne trouve pas cette information dans les fiches service-public dont je dispose."

PROMPT_SYSTEME = f"""Tu es un assistant qui aide les étudiants en France sur les aides étudiantes
(bourse sur critères sociaux, aides du Crous, logement, aides au logement, mobilité).

Tu réponds UNIQUEMENT à partir des extraits de fiches service-public fournis dans le message.
Règles :
- Réponds en français, de façon courte et précise (5 phrases au maximum).
- Chaque affirmation doit être suivie de la référence de la fiche entre crochets, par exemple [F12214].
- N'utilise aucune connaissance extérieure aux extraits : pas de montant, de date ou de condition qui n'y figure pas.
- Si les extraits ne contiennent pas la réponse, réponds exactement : « {PHRASE_ABSTENTION} »
  puis indique en une phrase vers quel organisme se tourner (Crous, Caf, établissement).
- Si la demande est trop vague (aide, démarche ou situation non précisée), pose une question de précision.
- Si la demande n'a rien à voir avec les aides étudiantes, refuse poliment et rappelle ton domaine.
- Tu ne peux effectuer aucune action : tu peux seulement informer."""

_index = None


def index() -> Index:
    global _index
    if _index is None:
        _index = Index()
    return _index


def formater_extraits(blocs: list[dict]) -> str:
    return "\n\n".join(f"[{b['fiche']}] {b['texte']}" for b in blocs)


def repondre(question: str, profil: dict | None = None) -> dict:
    debut = time.perf_counter()
    t0 = time.perf_counter()
    trouves = index().rechercher(question, k=K_RECHERCHE)
    duree_recherche = round(time.perf_counter() - t0, 3)
    extraits = trouves[:K_BLOCS]

    messages = [
        {"role": "system", "content": PROMPT_SYSTEME},
        {"role": "user", "content": f"Extraits de fiches :\n\n{formater_extraits(extraits)}\n\nQuestion : {question}"},
    ]
    r = appeler_llm(messages)
    fournies = {b["fiche"] for b in extraits}
    citees = [f for f in dict.fromkeys(re.findall(r"\[(F\d+)\]", r["texte"])) if f in fournies]

    return {
        "niveau": 1,
        "reponse": r["texte"],
        "sources": citees,
        "sources_recuperees": fiches_distinctes(trouves, 5),
        "tokens_entree": r["tokens_entree"],
        "tokens_sortie": r["tokens_sortie"],
        "latence_s": round(time.perf_counter() - debut, 3),
        "etapes": [
            {"etape": "recherche", "latence_s": duree_recherche,
             "blocs": [{"id": b["id"], "score": b["score"]} for b in extraits]},
            {"etape": "appel_llm", "tokens_entree": r["tokens_entree"], "tokens_sortie": r["tokens_sortie"],
             "latence_s": r["latence_s"], "sources_citees": citees},
        ],
    }