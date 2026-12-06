"""Appel au LLM (Groq, modèle ouvert) avec mesure des tokens et de la latence.

Tous les niveaux passent par la fonction appeler_llm, pour que les coûts soient mesurés de la même façon.
"""
import os
import time

from dotenv import load_dotenv
from groq import APIConnectionError, APITimeoutError, Groq, InternalServerError, RateLimitError

load_dotenv()
MODELE = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
_client = None


class LimiteQuotidienne(Exception):
    """Le quota de tokens par jour de l'offre gratuite est épuisé : inutile de réessayer tout de suite."""


def _get_client() -> Groq:
    global _client
    if _client is None:
        _client = Groq(api_key=os.getenv("LLM_API_KEY"), max_retries=0)  # on gère nous-mêmes les nouvelles tentatives
    return _client


def appeler_llm(messages: list[dict], tools: list[dict] | None = None, temperature: float = 0.0,
                max_tokens: int = 1500, essais: int = 5, modele: str | None = None) -> dict:
    """Envoie les messages au LLM et renvoie le message, les tokens et la durée.

    En cas de limite de débit (erreur 429), on attend puis on réessaie. Le temps d'attente est mesuré à part
    (attente_limite_s) : la latence ne compte que la durée de l'appel qui a réussi.
    """
    params = {"model": modele or MODELE, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    if tools:
        params["tools"] = tools
        params["tool_choice"] = "auto"
    attente, attente_totale = 5, 0.0
    for essai in range(essais):
        debut = time.perf_counter()
        try:
            rep = _get_client().chat.completions.create(**params)
        except RateLimitError as e:
            if "per day" in str(e) or "TPD" in str(e) or "RPD" in str(e):
                raise LimiteQuotidienne(str(e)) from None
            if essai == essais - 1:
                raise
            time.sleep(attente)
            attente_totale += attente
            attente *= 2
            continue
        except (APIConnectionError, APITimeoutError, InternalServerError):
            # coupure réseau ou incident côté Groq : on attend un peu et on réessaie
            if essai == essais - 1:
                raise
            time.sleep(attente)
            attente_totale += attente
            attente *= 2
            continue
        duree = time.perf_counter() - debut
        usage = rep.usage
        return {
            "message": rep.choices[0].message,
            "texte": rep.choices[0].message.content or "",
            "tokens_entree": usage.prompt_tokens if usage else 0,
            "tokens_sortie": usage.completion_tokens if usage else 0,
            "latence_s": round(duree, 3),
            "attente_limite_s": attente_totale,
        }