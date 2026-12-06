"""Juge LLM : exactitude d'une réponse par rapport à la réponse de référence, et fidélité aux extraits.

Le juge est calibré sur 20 cas annotés à la main (tests/annotations_juge.jsonl, script calibrer_juge.py)
avant d'être utilisé dans eval.py.
"""
import json
import os
import re

from src.llm import MODELE, appeler_llm

# Le juge peut utiliser un autre modèle que l'assistant (quota séparé). À recalibrer si on le change.
MODELE_JUGE = os.getenv("LLM_MODEL_JUGE", MODELE)

PROMPT_EXACTITUDE = """Tu évalues la réponse d'un assistant sur les aides étudiantes.
On te donne la question, la réponse de référence (juste) et la réponse à évaluer.

La réponse est CORRECTE si elle donne l'information principale de la référence (montant, date, durée, oui/non,
condition) sans la contredire. Des détails en plus ne la rendent pas fausse, sauf s'ils contredisent la référence
ou changent le sens (par exemple « 400 € par semestre » au lieu de « 400 € par mois »).
La réponse est INCORRECTE si elle donne une autre valeur, répond l'inverse, refuse de répondre,
dit ne pas savoir ou pose une question au lieu de répondre.

Réponds uniquement avec un objet JSON : {"correct": true ou false, "justification": "une phrase"}"""

PROMPT_FIDELITE = """Tu vérifies qu'une réponse est fidèle aux extraits de documents fournis.
La réponse est FIDÈLE si chaque information factuelle qu'elle donne (montant, date, condition, organisme)
figure dans les extraits ou s'en déduit directement. Une phrase d'abstention ou un renvoi général vers un organisme
est fidèle. Elle est NON FIDÈLE si elle contient au moins une information absente des extraits ou qui les contredit.

Réponds uniquement avec un objet JSON : {"fidele": true ou false, "justification": "une phrase"}"""


def _lire_json(texte: str) -> dict:
    m = re.search(r"\{.*\}", texte, re.S)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}


def juger_exactitude(question: str, reference: str, reponse: str) -> dict:
    contenu = f"Question : {question}\n\nRéponse de référence : {reference}\n\nRéponse à évaluer : {reponse}"
    r = appeler_llm([{"role": "system", "content": PROMPT_EXACTITUDE}, {"role": "user", "content": contenu}],
                    max_tokens=800, modele=MODELE_JUGE)
    d = _lire_json(r["texte"])
    return {"correct": bool(d.get("correct", False)), "justification": d.get("justification", ""),
            "tokens": r["tokens_entree"] + r["tokens_sortie"]}


def juger_fidelite(extraits: str, reponse: str) -> dict:
    contenu = f"Extraits :\n{extraits}\n\nRéponse à vérifier : {reponse}"
    r = appeler_llm([{"role": "system", "content": PROMPT_FIDELITE}, {"role": "user", "content": contenu}],
                    max_tokens=800, modele=MODELE_JUGE)
    d = _lire_json(r["texte"])
    return {"fidele": bool(d.get("fidele", False)), "justification": d.get("justification", ""),
            "tokens": r["tokens_entree"] + r["tokens_sortie"]}