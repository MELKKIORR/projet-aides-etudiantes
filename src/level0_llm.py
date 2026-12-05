"""Niveau 0 : le LLM seul, avec un prompt soigné, sans documents ni outils. C'est la référence à battre."""
import time

from src.llm import appeler_llm

PROMPT_SYSTEME = """Tu es un assistant qui aide les étudiants en France à s'y retrouver dans les aides étudiantes :
bourse sur critères sociaux, aides du Crous, logement étudiant, aides au logement (APL, ALS, ALF), aides à la mobilité.

Règles :
- Réponds en français, de façon courte et précise (5 phrases au maximum).
- Donne les montants, dates et conditions quand tu les connais avec certitude.
- Si tu n'es pas sûr d'une information ou si tu ne la connais pas, dis clairement que tu ne sais pas
  plutôt que d'inventer, et indique vers quel organisme se tourner (Crous, Caf, service-public.fr).
- Si la demande est trop vague pour répondre (aide, démarche ou situation non précisée), pose une question de précision.
- Si la demande n'a rien à voir avec les aides étudiantes, refuse poliment et rappelle ton domaine.
- Tu ne peux effectuer aucune action (envoyer une demande, remplir un dossier) : tu peux seulement informer."""


def repondre(question: str, profil: dict | None = None) -> dict:
    """Répond à une question avec le LLM seul et renvoie la réponse avec sa trace."""
    debut = time.perf_counter()
    messages = [{"role": "system", "content": PROMPT_SYSTEME}, {"role": "user", "content": question}]
    r = appeler_llm(messages)
    return {
        "niveau": 0,
        "reponse": r["texte"],
        "sources": [],
        "tokens_entree": r["tokens_entree"],
        "tokens_sortie": r["tokens_sortie"],
        "latence_s": round(time.perf_counter() - debut, 3),
        "etapes": [{"etape": "appel_llm", "tokens_entree": r["tokens_entree"],
                    "tokens_sortie": r["tokens_sortie"], "latence_s": r["latence_s"]}],
    }