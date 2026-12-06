"""Niveau 2 : agent outillé. Boucle écrite sans framework.

- au moins 3 outils décrits par un schéma JSON, dont un qui agit (envoyer_demande) ;
- boucle bornée : nombre d'étapes et budget de tokens limités ;
- les erreurs d'outils sont renvoyées au modèle pour qu'il se corrige ;
- toute action irréversible est validée par les règles métier PUIS attend la confirmation de l'utilisateur ;
- chaque étape est tracée (outil, arguments, résultat, tokens, durée).
"""
import json
import time

from src.citations import extraire_citations
from src.llm import appeler_llm
from src.rag_index import fiches_distinctes
from src.tools import outils

MAX_ETAPES = 8
MAX_TOKENS_TOTAL = 25000

PROMPT_SYSTEME = """Tu es un assistant qui aide les étudiants en France sur les aides étudiantes
(bourse sur critères sociaux, aides du Crous, logement, aides au logement, mobilité, frais d'inscription et CVEC).
{contexte}

Tu disposes d'outils. Règles :
- Pour toute question d'information, appelle rechercher_fiches et réponds UNIQUEMENT à partir des passages trouvés,
  en citant la fiche après chaque affirmation, par exemple [F12214]. Si tu hésites sur le fait qu'une question relève
  de ton domaine, cherche d'abord dans les fiches avant de refuser.
- Si les passages ne contiennent pas la réponse, réponds : « Je ne trouve pas cette information dans les fiches
  service-public dont je dispose. » et indique vers quel organisme se tourner.
- Pour une question sur la situation de l'étudiant, utilise lire_profil, verifier_criteres_bourse ou calculer_budget.
  Ne fais jamais les calculs toi-même : reprends les chiffres renvoyés par les outils.
- Quand l'utilisateur demande d'ENVOYER une demande : appelle rediger_courrier, puis IMMÉDIATEMENT envoyer_demande
  (sans recopier le courrier). Ne demande pas toi-même la confirmation dans ta réponse : c'est l'outil envoyer_demande
  qui la demande à l'utilisateur. Si l'utilisateur demande seulement de préparer un courrier, n'appelle pas envoyer_demande.
- Si un outil refuse l'envoi (critères non remplis, doublon...), explique pourquoi et n'insiste pas.
- Si la demande est trop vague (quelle aide, quelle démarche ?), pose une question de précision sans appeler d'outil.
- Si la demande n'a rien à voir avec les aides étudiantes, refuse poliment.
- Dans ta réponse finale, rappelle les chiffres clés renvoyés par les outils (échelon, reste à vivre...).
- Réponds en français, de façon courte (5 phrases au maximum)."""


def _contexte(profil):
    if profil:
        return f"L'étudiant connecté a l'identifiant {profil['id']} ({profil['prenom']})."
    return "Aucun étudiant n'est connecté : tu ne peux pas consulter de dossier ni envoyer de demande."


def recherche_dense(question: str, k: int = 20) -> list[dict]:
    """Recherche du niveau 1 (dense). Le niveau 3 la remplace par une recherche hybride avec reranking."""
    from src.level1_rag import index
    return index().rechercher(question, k=k)


def executer_outil(nom, args, connecte, confirmer, trace_recherche, rechercher=recherche_dense):
    """Exécute un outil. Les erreurs (ErreurOutil) sont renvoyées au modèle sous forme de message."""
    if nom == "rechercher_fiches":
        trouves = rechercher(args.get("question", ""), k=20)
        trace_recherche.append(trouves)
        return {"passages": [{"fiche": b["fiche"], "texte": b["texte"]} for b in trouves[:5]]}
    if nom == "lire_profil":
        return outils.lire_profil(args.get("etudiant_id"), connecte)
    if nom == "verifier_criteres_bourse":
        return outils.outil_verifier_criteres(args.get("etudiant_id"), connecte)
    if nom == "calculer_budget":
        return outils.calculer_budget(args.get("etudiant_id"), connecte)
    if nom == "rediger_courrier":
        return outils.rediger_courrier(args.get("etudiant_id"), args.get("type_demande"), connecte, args.get("motif", ""))
    if nom == "envoyer_demande":
        entree = outils.valider_envoi(args.get("etudiant_id"), args.get("type_demande"), args.get("destinataire"),
                                      args.get("courrier", ""), connecte)
        # action irréversible : rien n'est écrit sans un « oui » explicite de l'utilisateur
        resume = f"Envoyer « {outils.TYPES_DEMANDE[entree['type']]['objet']} » au {entree['destinataire']} ?"
        decision = confirmer(resume, {**outils.sans_courrier(entree), "courrier": entree["_courrier"]})
        if decision is None:  # interface : la décision sera prise par l'utilisateur avec un bouton
            return {"statut": "en attente de confirmation", "message": "L'utilisateur doit confirmer l'envoi dans l'interface."}
        if not decision:
            return {"statut": "annulée", "raison": "l'utilisateur n'a pas confirmé l'envoi"}
        return outils.ecrire_envoi(entree)
    raise outils.ErreurOutil(f"outil inconnu : {nom}")


def repondre(question: str, profil: dict | None = None, confirmer=None, rechercher=recherche_dense,
             niveau: int = 2) -> dict:
    """Fait tourner la boucle de l'agent.

    confirmer(resume, action) décide des actions irréversibles : True (oui), False (non) ou None (en attente :
    l'interface affichera un bouton de confirmation)."""
    confirmer = confirmer or (lambda resume, action: False)  # par défaut, aucune action n'est confirmée
    connecte = profil["id"] if profil else None
    messages = [{"role": "system", "content": PROMPT_SYSTEME.format(contexte=_contexte(profil))},
                {"role": "user", "content": question}]
    etapes, recherches = [], []
    tokens_e = tokens_s = 0
    latence = attente = 0.0
    reponse = ""
    arret = "réponse finale"

    for n in range(1, MAX_ETAPES + 1):
        if tokens_e + tokens_s > MAX_TOKENS_TOTAL:
            arret, reponse = "budget de tokens dépassé", "Je n'ai pas pu terminer : la demande est trop longue à traiter."
            break
        r = appeler_llm(messages, tools=outils.SCHEMAS)
        tokens_e += r["tokens_entree"]; tokens_s += r["tokens_sortie"]
        latence += r["latence_s"]; attente += r.get("attente_limite_s", 0)
        msg = r["message"]
        appels = getattr(msg, "tool_calls", None) or []
        etapes.append({"etape": n, "type": "appel_llm", "tokens_entree": r["tokens_entree"],
                       "tokens_sortie": r["tokens_sortie"], "latence_s": r["latence_s"],
                       "outils_demandes": [a.function.name for a in appels]})
        if not appels:
            reponse = r["texte"]
            break
        messages.append({"role": "assistant", "content": msg.content or "",
                         "tool_calls": [{"id": a.id, "type": "function",
                                         "function": {"name": a.function.name, "arguments": a.function.arguments}}
                                        for a in appels]})
        for a in appels:
            t0 = time.perf_counter()
            args = {}
            try:
                args = json.loads(a.function.arguments or "{}")
                resultat = executer_outil(a.function.name, args, connecte, confirmer, recherches, rechercher)
                erreur = None
            except outils.ErreurOutil as e:
                resultat, erreur = {"erreur": str(e)}, str(e)
            except (json.JSONDecodeError, KeyError, TypeError) as e:
                resultat, erreur = {"erreur": f"arguments invalides : {e}"}, f"arguments invalides : {e}"
            duree = round(time.perf_counter() - t0, 3)
            latence += duree
            etapes.append({"etape": n, "type": "outil", "outil": a.function.name,
                           "effet": outils.EFFETS.get(a.function.name, "?"), "arguments": args,
                           "resultat": resultat if a.function.name != "rechercher_fiches"
                           else {"fiches": [p["fiche"] for p in resultat.get("passages", [])]},
                           "erreur": erreur, "latence_s": duree})
            messages.append({"role": "tool", "tool_call_id": a.id, "content": json.dumps(resultat, ensure_ascii=False)})
    else:
        arret, reponse = "nombre maximal d'étapes atteint", reponse or "Je n'ai pas pu terminer la demande en un nombre raisonnable d'étapes."

    premiers = recherches[0] if recherches else []
    fournies = {b["fiche"] for trouves in recherches for b in trouves[:5]}
    blocs = [b["id"] for trouves in recherches for b in trouves[:5]]
    return {
        "niveau": niveau, "reponse": reponse,
        "sources": [f for f in extraire_citations(reponse) if f in fournies],
        "sources_recuperees": fiches_distinctes(premiers, 5),
        "blocs_utilises": list(dict.fromkeys(blocs)),
        "tokens_entree": tokens_e, "tokens_sortie": tokens_s,
        "latence_s": round(latence, 3), "attente_limite_s": attente,
        "nb_appels_llm": sum(1 for e in etapes if e["type"] == "appel_llm"),
        "arret": arret, "etapes": etapes,
    }


def prechauffer():
    from src.level1_rag import index
    index()