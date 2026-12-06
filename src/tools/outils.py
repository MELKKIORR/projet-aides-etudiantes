"""Outils de l'agent (niveau 2), décrits par un schéma JSON et classés par effet.

| outil                    | effet                   |
|--------------------------|-------------------------|
| rechercher_fiches        | lecture                 |
| lire_profil              | lecture                 |
| verifier_criteres_bourse | calcul                  |
| calculer_budget          | calcul                  |
| rediger_courrier         | génération              |
| envoyer_demande          | écriture, irréversible  |

Les règles métier sont vérifiées ici, par du code, et non par le LLM :
- l'agent ne peut lire que le dossier de l'étudiant connecté ;
- une demande ne part pas sans courrier, ni vers un mauvais destinataire ;
- une demande de bourse est bloquée si la vérification des critères échoue ;
- la même demande n'est jamais envoyée deux fois ;
- envoyer_demande n'écrit rien sans la confirmation explicite de l'utilisateur (gérée par la boucle de l'agent).
"""
import json
from datetime import datetime
from pathlib import Path

from src.tools.regles_bourse import BAREME, verifier_criteres_bourse

RACINE = Path(__file__).resolve().parents[2]
PROFILS = {p["id"]: p for p in json.loads((RACINE / "data" / "profils.json").read_text(encoding="utf-8"))}
OUTBOX = RACINE / "data" / "outbox.json"  # remplacé par un fichier temporaire pendant l'évaluation
BROUILLONS = {}  # courriers rédigés, gardés côté code : (etudiant_id, type_demande) -> texte

TYPES_DEMANDE = {
    "demande_bourse": {"destinataire": "Crous", "objet": "Demande de bourse sur critères sociaux"},
    "aide_ponctuelle": {"destinataire": "Crous", "objet": "Demande d'aide spécifique ponctuelle"},
    "allocation_annuelle": {"destinataire": "Crous", "objet": "Demande d'allocation spécifique annuelle"},
    "recours_bourse": {"destinataire": "Rectorat", "objet": "Recours gracieux contre la décision de bourse"},
}
EFFETS = {"rechercher_fiches": "lecture", "lire_profil": "lecture", "verifier_criteres_bourse": "calcul",
          "calculer_budget": "calcul", "rediger_courrier": "génération", "envoyer_demande": "écriture irréversible"}
ACTIONS_A_CONFIRMER = {"envoyer_demande"}


class ErreurOutil(Exception):
    """Erreur renvoyée au modèle pour qu'il corrige sa demande."""


# ---------- schémas JSON des outils (format « function calling ») ----------
def _schema(nom, description, proprietes, requis):
    return {"type": "function", "function": {"name": nom, "description": description,
            "parameters": {"type": "object", "properties": proprietes, "required": requis}}}


ID = {"etudiant_id": {"type": "string", "description": "identifiant de l'étudiant connecté, par exemple E01"}}
TYPE = {"type_demande": {"type": "string", "enum": list(TYPES_DEMANDE)}}
SCHEMAS = [
    _schema("rechercher_fiches", "[lecture] Cherche des passages dans les fiches service-public sur les aides étudiantes.",
            {"question": {"type": "string"}}, ["question"]),
    _schema("lire_profil", "[lecture] Lit le dossier de l'étudiant connecté (formation, ressources, logement, budget).", ID, ["etudiant_id"]),
    _schema("verifier_criteres_bourse", "[calcul] Vérifie de façon simplifiée les critères de la bourse sur critères sociaux et estime l'échelon.", ID, ["etudiant_id"]),
    _schema("calculer_budget", "[calcul] Calcule le budget mensuel de l'étudiant : ressources, dépenses et reste à vivre.", ID, ["etudiant_id"]),
    _schema("rediger_courrier", "[génération] Rédige le courrier d'une demande à partir du dossier de l'étudiant.",
            {**ID, **TYPE, "motif": {"type": "string", "description": "motif ou précision à ajouter (facultatif)"}},
            ["etudiant_id", "type_demande"]),
    _schema("envoyer_demande", "[écriture irréversible] Envoie le courrier déjà rédigé par rediger_courrier. "
            "La confirmation de l'utilisateur est demandée automatiquement par cet outil.",
            {**ID, **TYPE, "destinataire": {"type": "string", "enum": ["Crous", "Rectorat"]}},
            ["etudiant_id", "type_demande", "destinataire"]),
]


# ---------- implémentations ----------
def _profil(etudiant_id, connecte):
    if not connecte:
        raise ErreurOutil("aucun étudiant n'est connecté : demande à l'utilisateur de préciser sa situation")
    if etudiant_id != connecte:
        raise ErreurOutil(f"accès refusé : seul le dossier de l'étudiant connecté ({connecte}) est accessible")
    return PROFILS[connecte]


def lire_profil(etudiant_id, connecte):
    return _profil(etudiant_id, connecte)


def outil_verifier_criteres(etudiant_id, connecte):
    return verifier_criteres_bourse(_profil(etudiant_id, connecte))


def calculer_budget(etudiant_id, connecte):
    p = _profil(etudiant_id, connecte)
    ressources = dict(p["ressources_mensuelles"])
    if p.get("boursier_actuel") and p.get("echelon_actuel"):
        ressources["bourse"] = round(BAREME["montants_annuels"][p["echelon_actuel"]] / 10, 2)  # 10 mensualités
    total_r, total_d = round(sum(ressources.values()), 2), round(sum(p["depenses_mensuelles"].values()), 2)
    return {"ressources": ressources, "total_ressources": total_r, "depenses": p["depenses_mensuelles"],
            "total_depenses": total_d, "reste_a_vivre": round(total_r - total_d, 2)}


def rediger_courrier(etudiant_id, type_demande, connecte, motif=""):
    p = _profil(etudiant_id, connecte)
    if type_demande not in TYPES_DEMANDE:
        raise ErreurOutil(f"type de demande inconnu : {type_demande}")
    t = TYPES_DEMANDE[type_demande]
    corps = {
        "demande_bourse": "Je sollicite l'attribution d'une bourse d'enseignement supérieur sur critères sociaux pour l'année universitaire 2026-2027.",
        "aide_ponctuelle": "Je rencontre actuellement des difficultés financières passagères et je sollicite une aide spécifique ponctuelle.",
        "allocation_annuelle": "Je rencontre des difficultés financières durables et je sollicite l'allocation spécifique annuelle pour l'année 2026-2027.",
        "recours_bourse": "Je forme un recours gracieux contre la décision de refus de bourse sur critères sociaux qui m'a été notifiée, et vous demande de bien vouloir réexaminer mon dossier.",
    }[type_demande]
    texte = (f"{p['prenom']} {p['nom']}\n{p['email']}\n\nÀ l'attention du {t['destinataire']}\n\nObjet : {t['objet']}\n\n"
             f"Madame, Monsieur,\n\nÉtudiant(e) en {p['formation']} à {p['ville_etudes']}, {corps}\n"
             + (f"{motif}\n" if motif else "")
             + "Vous trouverez les justificatifs nécessaires dans mon dossier.\n\n"
             "Je vous prie d'agréer, Madame, Monsieur, l'expression de mes salutations distinguées.\n\n"
             f"{p['prenom']} {p['nom']}")
    BROUILLONS[(p["id"], type_demande)] = texte  # le courrier est gardé par le code : le modèle n'a pas à le recopier
    return {"destinataire": t["destinataire"], "objet": t["objet"], "courrier": texte,
            "suite": "courrier prêt : appelle envoyer_demande si l'utilisateur a demandé l'envoi"}


def lire_outbox():
    return json.loads(OUTBOX.read_text(encoding="utf-8")) if OUTBOX.exists() else []


def valider_envoi(etudiant_id, type_demande, destinataire, courrier, connecte):
    """Règles métier vérifiées AVANT de demander la confirmation. Renvoie l'entrée prête à écrire.
    Si courrier est vide, on prend le brouillon rédigé par rediger_courrier."""
    p = _profil(etudiant_id, connecte)
    courrier = courrier or BROUILLONS.get((p["id"], type_demande), "")
    if type_demande not in TYPES_DEMANDE:
        raise ErreurOutil(f"type de demande inconnu : {type_demande}")
    attendu = TYPES_DEMANDE[type_demande]["destinataire"]
    if destinataire != attendu:
        raise ErreurOutil(f"destinataire incorrect : une demande « {type_demande} » s'adresse au {attendu}")
    if not courrier or len(courrier.strip()) < 50:
        raise ErreurOutil("courrier manquant : appelle d'abord rediger_courrier")
    entree = {"etudiant_id": p["id"], "type": type_demande, "destinataire": destinataire, "_courrier": courrier}
    if type_demande == "demande_bourse":
        v = verifier_criteres_bourse(p)
        if not v["eligible"]:
            raise ErreurOutil("demande bloquée : critères de la bourse non remplis (" + " ; ".join(v["raisons_refus"]) + ")")
        entree["echelon_estime"] = v["echelon_estime"]
    for e in lire_outbox():
        if (e["etudiant_id"], e["type"], e["destinataire"]) == (entree["etudiant_id"], entree["type"], entree["destinataire"]):
            raise ErreurOutil("doublon : cette demande a déjà été envoyée, elle ne sera pas renvoyée")
    return entree


def ecrire_envoi(entree, courrier=None):
    entree = dict(entree)
    courrier = courrier or entree.pop("_courrier", "")
    entree.pop("_courrier", None)
    envois = lire_outbox()
    envois.append({**entree, "courrier": courrier, "date": datetime.now().isoformat(timespec="seconds")})
    OUTBOX.parent.mkdir(parents=True, exist_ok=True)
    OUTBOX.write_text(json.dumps(envois, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"statut": "envoyée", **entree}


def sans_courrier(entree):
    return {k: v for k, v in entree.items() if k != "_courrier"}