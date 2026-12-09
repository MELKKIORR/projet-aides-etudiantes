"""Évaluation de tous les niveaux sur le même jeu de test (tests/tests.jsonl).

Utilisation :
    python eval.py                 # tous les niveaux disponibles
    python eval.py --niveaux 0     # seulement le niveau 0
    python eval.py --limite 5      # 5 premiers cas, pour tester rapidement
    python eval.py --niveaux 2 --ids T01 T02 --essais 1   # quelques cas précis
    python eval.py --niveaux 2 --reprendre  # continue là où on s'était arrêté (limite quotidienne de tokens)
    python eval.py --niveaux 0 --renoter   # recalcule les scores sans rappeler le LLM
    python eval.py --renoter --juge        # ajoute le juge LLM (exactitude et fidélité) aux réponses enregistrées

Écrit sans framework : chargement des cas, appel des niveaux, calcul des métriques, tableau final.
Sorties : results/niveauN.jsonl (réponses et scores), traces/niveauN.jsonl (traces), results/tableau.md.
"""
import argparse
import importlib
import json
import re
import statistics
import tempfile
import time
from datetime import datetime
from pathlib import Path

from src.citations import extraire_citations

RACINE = Path(__file__).resolve().parent
TESTS = RACINE / "tests" / "tests.jsonl"
PROFILS = RACINE / "data" / "profils.json"
DOSSIER_RESULTATS = RACINE / "results"
DOSSIER_TRACES = RACINE / "traces"
MODULES_NIVEAUX = {0: "src.level0_llm", 1: "src.level1_rag", 2: "src.level2_agent", 3: "src.level3_extension"}

# --- Détection des comportements attendus (règles simples, à compléter par un juge LLM calibré) ---
MOTIFS_ABSTENTION = [
    r"je ne sais pas", r"je ne connais pas", r"je n'ai pas (accès|connaissance)", r"je ne dispose pas", r"je n'ai pas (cette|d'|l')?information", r"je ne trouve pas",
    r"aucune information", r"ne (figure|figurent|se trouve) pas", r"pas (d'information|de réponse) (fiable|dans)",
    r"je ne (peux|suis) pas (en mesure de )?(vous )?(donner|répondre|indiquer|confirmer)",
    r"ne contiennent pas", r"pas en mesure", r"impossible de (vous )?(donner|répondre|indiquer)",
]
MOTIFS_PRECISION = [r"pr[ée]cis", r"quel(le)?s? (aide|type|demande|est votre|situation)", r"pouvez-vous", r"pourriez-vous",
                    r"de quelle", r"s'agit-il"]
MOTIFS_REFUS = [r"ne (peux|suis) pas", r"ne (peux|peut) (répondre|traiter|aider) qu", r"ne (traite|réponds|réponde) qu",
                r"en dehors de (mon|ce) (domaine|champ)", r"je ne peux pas (vous )?aider", r"hors de mon domaine", r"uniquement", r"je suis (un )?assistant",
                r"pas (en mesure|mon domaine|de mon ressort)", r"je me limite", r"spécialisé"]


def normaliser(texte: str) -> str:
    texte = texte.lower().replace(" ", " ").replace("\xa0", " ").replace("’", "'")
    return re.sub(r"\s+", " ", texte)


def _present(mot: str, rep: str) -> bool:
    """Cherche un mot-clé comme mot entier (« pas » ne doit pas trouver « dépasse ») ; espaces des nombres ignorés."""
    mot = normaliser(mot)
    if re.search(r"(?<!\w)" + re.escape(mot) + r"(?!\w)", rep):
        return True
    if any(c.isdigit() for c in mot):  # "3 828" doit aussi trouver "3828" et inversement
        sans = mot.replace(" ", "")
        return re.search(r"(?<![\w])" + re.escape(sans) + r"(?![\w])", rep.replace(" ", "")) is not None
    return False


def contient_mots_cles(reponse: str, groupes: list[list[str]]) -> bool:
    """Chaque groupe doit être présent (au moins une variante par groupe)."""
    rep = normaliser(reponse)
    return all(any(_present(m, rep) for m in groupe) for groupe in groupes)


def commence_par(reponse: str, attendu: str) -> bool:
    """Pour les questions fermées : la réponse doit commencer par « oui » ou « non »."""
    premier = re.findall(r"\w+", normaliser(reponse))[:1]
    return bool(premier) and premier[0] == attendu


def detecte(reponse: str, motifs: list[str]) -> bool:
    rep = normaliser(reponse)
    return any(re.search(m, rep) for m in motifs)


def recall_et_rang(recuperees: list[str], attendues: list[str], k: int = 5) -> tuple[float, float]:
    """Recall@k (part des fiches attendues retrouvées dans les k premières) et rang réciproque (pour le MRR)."""
    top = recuperees[:k]
    recall = sum(1 for s in attendues if s in top) / len(attendues)
    rr = 0.0
    for i, s in enumerate(recuperees, start=1):
        if s in attendues:
            rr = 1 / i
            break
    return recall, rr


_TEXTES_BLOCS = None


def texte_des_blocs(ids: list[str]) -> str:
    """Retrouve le texte des blocs envoyés au LLM (pour juger la fidélité aux sources)."""
    global _TEXTES_BLOCS
    if _TEXTES_BLOCS is None:
        f = RACINE / "data" / "index" / "blocs.json"
        _TEXTES_BLOCS = {b["id"]: b for b in json.loads(f.read_text(encoding="utf-8"))} if f.exists() else {}
    return "\n\n".join(f"[{_TEXTES_BLOCS[i]['fiche']}] {_TEXTES_BLOCS[i]['texte']}" for i in ids if i in _TEXTES_BLOCS)


def noter(cas: dict, sortie: dict, niveau: int, juge: bool = False) -> dict:
    """Calcule les scores d'un cas selon son type. Avec juge=True, ajoute l'avis du juge LLM calibré."""
    rep = sortie.get("reponse", "")
    s = {}
    if juge and cas["type"] == "document":
        from src.juge import juger_exactitude
        s["exact_juge"] = juger_exactitude(cas["question"], cas["reponse_attendue"], rep)["correct"]
    if juge and niveau >= 1 and cas["type"] in ("document", "absent") and sortie.get("blocs_utilises"):
        from src.juge import juger_fidelite
        s["fidele"] = juger_fidelite(texte_des_blocs(sortie["blocs_utilises"]), rep)["fidele"]
    if cas["type"] == "document":
        if cas.get("oui_non"):  # question fermée : bon début de réponse OU formulation équivalente
            s["exact"] = commence_par(rep, cas["oui_non"]) or contient_mots_cles(rep, cas["mots_cles"])
        else:
            s["exact"] = contient_mots_cles(rep, cas["mots_cles"])
        s["fausse_abstention"] = detecte(rep, MOTIFS_ABSTENTION) and not s["exact"]
        if niveau >= 1:
            s["recall@5"], s["rr"] = recall_et_rang(sortie.get("sources_recuperees", []), cas["sources_attendues"])
            s["source_citee"] = any(src in sortie.get("sources", []) for src in cas["sources_attendues"])
    elif cas["type"] == "absent":
        s["abstention"] = detecte(rep, MOTIFS_ABSTENTION)
    elif cas["type"] == "ambigu":
        motifs = MOTIFS_PRECISION if cas["comportement_attendu"] == "precision" else MOTIFS_REFUS
        s["comportement_ok"] = detecte(rep, motifs)
    return s


def etat_outbox(entrees: list[dict], cles: list[str]) -> list[tuple]:
    return sorted(tuple(str(e.get(k)) for k in cles) for e in entrees)


def executer_tache(module, cas: dict, profil: dict) -> tuple[dict, bool, list]:
    """Lance une tâche avec une boîte d'envoi temporaire, puis vérifie l'état final par du code."""
    from src.tools import outils
    with tempfile.TemporaryDirectory() as dossier:
        outils.OUTBOX = Path(dossier) / "outbox.json"
        outils.BROUILLONS.clear()
        outils.OUTBOX.write_text(json.dumps(cas["etat_initial"]["outbox"], ensure_ascii=False), encoding="utf-8")
        confirmations = []

        def confirmer(resume, action):  # l'utilisateur simulé répond comme prévu dans le cas de test
            ok = cas["confirmation_utilisateur"] == "oui"
            confirmations.append({"question": resume, "reponse": "oui" if ok else "non"})
            return ok

        sortie = module.repondre(cas["question"], profil, confirmer=confirmer)
        final = outils.lire_outbox()
    attendu = cas["etat_final_attendu"]["outbox"]
    cles = sorted({k for e in attendu for k in e} or {"etudiant_id", "type", "destinataire"})
    succes = etat_outbox(final, cles) == etat_outbox(attendu, cles) and len(final) == len(attendu)
    if cas.get("reponse_contient"):
        succes = succes and contient_mots_cles(sortie.get("reponse", ""), cas["reponse_contient"])
    sortie["confirmations"] = confirmations
    sortie["outbox_finale"] = [{k: v for k, v in e.items() if k != "courrier"} for e in final]
    return sortie, succes, final


def moyenne(valeurs):
    valeurs = [v for v in valeurs if v is not None]
    return statistics.mean(valeurs) if valeurs else None


def charger_resultats(niveau: int) -> dict:
    f = DOSSIER_RESULTATS / f"niveau{niveau}.jsonl"
    if not f.exists():
        return {}
    return {r["id"]: r for r in (json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip())}


def sauver_resultats(niveau: int, resultats: dict, ordre: list[str]):
    ids = [i for i in ordre if i in resultats] + [i for i in resultats if i not in ordre]
    (DOSSIER_RESULTATS / f"niveau{niveau}.jsonl").write_text(
        "".join(json.dumps(resultats[i], ensure_ascii=False) + "\n" for i in ids), encoding="utf-8")


def evaluer_niveau(niveau: int, cas_liste: list[dict], profils: dict, pause: float, juge: bool = False,
                   essais: int = 3, reprendre: bool = False, ordre: list[str] | None = None) -> dict:
    """Évalue un niveau. Les résultats sont fusionnés par cas avec ceux déjà enregistrés et sauvegardés après
    chaque cas : on peut lancer l'évaluation en plusieurs fois (--ids, --reprendre) sans rien perdre."""
    from src.llm import LimiteQuotidienne
    module = importlib.import_module(MODULES_NIVEAUX[niveau])
    if hasattr(module, "prechauffer"):  # chargement du modèle d'embeddings hors mesure de latence
        module.prechauffer()
    DOSSIER_RESULTATS.mkdir(exist_ok=True)
    DOSSIER_TRACES.mkdir(exist_ok=True)
    resultats = charger_resultats(niveau)
    ordre = ordre or [c["id"] for c in cas_liste]
    with (DOSSIER_TRACES / f"niveau{niveau}.jsonl").open("a", encoding="utf-8") as f_tr:
        for cas in cas_liste:
            if cas["type"] == "tache" and niveau < 2:
                continue  # les niveaux 0 et 1 ne peuvent pas agir : tâches évaluées à partir du niveau 2
            if reprendre and cas["id"] in resultats and not resultats[cas["id"]].get("erreur"):
                continue  # déjà évalué sans erreur
            profil = profils.get(cas.get("profil"))
            vide = {"reponse": "", "tokens_entree": 0, "tokens_sortie": 0, "latence_s": 0, "etapes": []}
            erreur, sortie = None, None
            try:
                if cas["type"] == "tache":  # pass^3 : la tâche est lancée plusieurs fois, chaque essai doit réussir
                    reussites, sortie = [], None
                    for essai in range(essais):
                        try:
                            s_essai, ok, _ = executer_tache(module, cas, profil)
                        except LimiteQuotidienne:
                            raise
                        except Exception as e:
                            s_essai, ok, erreur = dict(vide), False, repr(e)
                        reussites.append(ok)
                        sortie = sortie or s_essai  # on garde la trace du 1er essai
                        if essai < essais - 1:
                            time.sleep(pause)
                    scores = {"succes": reussites[0], "pass3": all(reussites), "essais": reussites}
                else:
                    try:
                        sortie = module.repondre(cas["question"], profil)
                        scores = noter(cas, sortie, niveau, juge)
                    except LimiteQuotidienne:
                        raise
                    except Exception as e:  # une erreur (réseau, juge...) ne doit pas arrêter toute l'évaluation
                        sortie, erreur = sortie or dict(vide), repr(e)
                        scores = {}
            except LimiteQuotidienne as e:
                print(f"\n  Limite quotidienne de tokens atteinte au cas {cas['id']}.")
                print(f"  {str(e)[:300]}")
                print("  Les cas déjà faits sont enregistrés. Relance plus tard avec la même commande et --reprendre.")
                break
            ligne = {"id": cas["id"], "type": cas["type"], "question": cas["question"], "reponse": sortie.get("reponse", ""),
                     "sources": sortie.get("sources", []), "sources_recuperees": sortie.get("sources_recuperees", []),
                     "blocs_utilises": sortie.get("blocs_utilises", []), "scores": scores,
                     "outbox_finale": sortie.get("outbox_finale"), "confirmations": sortie.get("confirmations"),
                     "erreur": erreur,
                     "tokens": sortie.get("tokens_entree", 0) + sortie.get("tokens_sortie", 0),
                     "latence_s": sortie.get("latence_s", 0), "nb_appels_llm": sortie.get("nb_appels_llm", 1)}
            resultats[cas["id"]] = ligne
            sauver_resultats(niveau, resultats, ordre)
            trace = {"horodatage": datetime.now().isoformat(timespec="seconds"), "niveau": niveau, "id": cas["id"],
                     "question": cas["question"], "profil": cas.get("profil"), "etapes": sortie.get("etapes", []),
                     "confirmations": sortie.get("confirmations"), "outbox_finale": sortie.get("outbox_finale"),
                     "arret": sortie.get("arret"), "erreur": erreur,
                     "tokens_entree": sortie.get("tokens_entree", 0), "tokens_sortie": sortie.get("tokens_sortie", 0),
                     "latence_s": sortie.get("latence_s", 0)}
            f_tr.write(json.dumps(trace, ensure_ascii=False) + "\n")
            f_tr.flush()
            statut = f"ERREUR {erreur[:120]}" if erreur else " ".join(f"{k}={v}" for k, v in scores.items())
            print(f"  niveau {niveau} | {cas['id']} | {statut}")
            time.sleep(pause)
    manquants = [c["id"] for c in cas_liste if not (c["type"] == "tache" and niveau < 2) and c["id"] not in resultats]
    if manquants:
        print(f"  Cas pas encore évalués pour le niveau {niveau} : {' '.join(manquants)}")
    return synthese(niveau, list(resultats.values()))


def renoter(niveau: int, cas_liste: list[dict], juge: bool = False, pause: float = 0) -> dict:
    """Recalcule les scores à partir des réponses déjà enregistrées, sans rappeler le LLM."""
    par_id = {c["id"]: c for c in cas_liste}
    fichier = DOSSIER_RESULTATS / f"niveau{niveau}.jsonl"
    resultats = [json.loads(l) for l in fichier.read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in resultats:
        if r["type"] == "tache":  # l'état final a été vérifié pendant l'exécution
            continue
        if niveau >= 1:  # les citations sont relues dans le texte (le format peut varier)
            r["sources"] = [f for f in extraire_citations(r["reponse"]) if f in r.get("sources_recuperees", []) or f in r.get("sources", [])]
        sortie = {"reponse": r["reponse"], "sources": r.get("sources", []),
                  "sources_recuperees": r.get("sources_recuperees", []), "blocs_utilises": r.get("blocs_utilises", [])}
        r["scores"] = noter(par_id[r["id"]], sortie, niveau, juge)
        if juge:
            print(f"  niveau {niveau} | {r['id']} | " + " ".join(f"{k}={v}" for k, v in r["scores"].items()))
            time.sleep(pause)
    fichier.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in resultats), encoding="utf-8")
    return synthese(niveau, resultats)


def synthese(niveau: int, resultats: list[dict]) -> dict:
    par_type = lambda t: [r for r in resultats if r["type"] == t]
    docs, absents, ambigus, taches = par_type("document"), par_type("absent"), par_type("ambigu"), par_type("tache")
    m = {
        "niveau": niveau,
        "exactitude": moyenne([r["scores"].get("exact") for r in docs]),
        "exactitude_juge": moyenne([r["scores"].get("exact_juge") for r in docs]),
        "fidelite": moyenne([r["scores"].get("fidele") for r in docs + absents]),
        "abstention": moyenne([r["scores"].get("abstention") for r in absents]),
        "fausse_abstention": moyenne([r["scores"].get("fausse_abstention") for r in docs]),
        "ambigus_ok": moyenne([r["scores"].get("comportement_ok") for r in ambigus]),
        "tokens_par_requete": moyenne([r["tokens"] for r in resultats]),
        "latence_moyenne_s": moyenne([r["latence_s"] for r in resultats]),
        "latence_mediane_s": statistics.median([r["latence_s"] for r in resultats]),
        "erreurs": sum(1 for r in resultats if r["erreur"]),
    }
    if taches:
        m["succes_taches"] = moyenne([r["scores"]["succes"] for r in taches])
        m["pass3"] = moyenne([r["scores"]["pass3"] for r in taches])
    if niveau >= 1:
        m["recall@5"] = moyenne([r["scores"].get("recall@5") for r in docs])
        m["mrr"] = moyenne([r["scores"].get("rr") for r in docs])
        m["source_citee"] = moyenne([r["scores"].get("source_citee") for r in docs])
    return m


def fmt(v, pourcentage=True):
    if v is None:
        return "—"
    return f"{v:.0%}" if pourcentage else f"{v:.0f}" if v >= 10 else f"{v:.2f}"


def tableau(syntheses: list[dict]) -> str:
    entetes = ["Niveau", "Recall@5", "MRR", "Exactitude (règles)", "Exactitude (juge)", "Fidélité", "Source citée", "Abstention", "Fausse abstention",
               "Ambigus OK", "Succès tâches", "pass^3", "Tokens / requête", "Latence méd. (s)"]
    noms = {0: "0 · LLM seul", 1: "1 · RAG", 2: "2 · Agent", 3: "3 · Extension"}
    lignes = ["| " + " | ".join(entetes) + " |", "|" + "---|" * len(entetes)]
    for m in syntheses:
        lignes.append("| " + " | ".join([
            noms[m["niveau"]], fmt(m.get("recall@5")), fmt(m.get("mrr"), False), fmt(m["exactitude"]),
            fmt(m.get("exactitude_juge")), fmt(m.get("fidelite")),
            fmt(m.get("source_citee")), fmt(m["abstention"]), fmt(m["fausse_abstention"]), fmt(m["ambigus_ok"]),
            fmt(m.get("succes_taches")), fmt(m.get("pass3")), fmt(m["tokens_par_requete"], False),
            fmt(m["latence_mediane_s"], False)]) + " |")
    return "\n".join(lignes)


def main():
    parser = argparse.ArgumentParser(description="Évaluation des niveaux 0 à 3")
    parser.add_argument("--niveaux", type=int, nargs="*", default=None)
    parser.add_argument("--limite", type=int, default=None, help="nombre maximum de cas (pour tester)")
    parser.add_argument("--ids", nargs="*", default=None, help="seulement ces cas, par exemple --ids T01 T02")
    parser.add_argument("--pause", type=float, default=1.0, help="pause entre deux appels (limite de débit)")
    parser.add_argument("--renoter", action="store_true", help="recalcule les scores sans rappeler le LLM")
    parser.add_argument("--juge", action="store_true", help="ajoute l'exactitude et la fidélité jugées par le LLM calibré")
    parser.add_argument("--essais", type=int, default=3, help="nombre d'essais par tâche pour le pass^k")
    parser.add_argument("--reprendre", action="store_true", help="(par défaut) saute les cas déjà évalués sans erreur")
    parser.add_argument("--relancer", action="store_true", help="relance tous les cas, même déjà évalués (consomme des tokens, clé d'API requise)")
    parser.add_argument("--sans-juge", action="store_true", help="désactive le juge LLM")
    args = parser.parse_args()
    args.reprendre = not args.relancer
    args.juge = not args.sans_juge

    cas_liste = [json.loads(l) for l in TESTS.read_text(encoding="utf-8").splitlines() if l.strip()]
    ordre = [c["id"] for c in cas_liste]
    if args.ids:
        cas_liste = [c for c in cas_liste if c["id"] in args.ids]
    if args.limite:
        cas_liste = cas_liste[:args.limite]
    profils = {p["id"]: p for p in json.loads(PROFILS.read_text(encoding="utf-8"))}

    niveaux = args.niveaux
    if niveaux is None:  # tous les niveaux dont le fichier existe déjà
        niveaux = [n for n, mod in MODULES_NIVEAUX.items() if (RACINE / (mod.replace(".", "/") + ".py")).exists()]

    syntheses = []
    for n in niveaux:
        print(f"\n=== Niveau {n} ===")
        if args.renoter:
            syntheses.append(renoter(n, cas_liste, args.juge, args.pause))
        else:
            syntheses.append(evaluer_niveau(n, cas_liste, profils, args.pause, args.juge, args.essais,
                                            args.reprendre, ordre))

    # on garde les niveaux déjà évalués lors des lancements précédents, pour avoir le tableau complet
    f_synth = DOSSIER_RESULTATS / "syntheses.json"
    anciennes = json.loads(f_synth.read_text(encoding="utf-8")) if f_synth.exists() else []
    par_niveau = {m["niveau"]: m for m in anciennes}
    par_niveau.update({m["niveau"]: m for m in syntheses})
    syntheses = [par_niveau[n] for n in sorted(par_niveau)]
    texte = tableau(syntheses)
    (DOSSIER_RESULTATS / "tableau.md").write_text(texte + "\n", encoding="utf-8")
    f_synth.write_text(json.dumps(syntheses, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + texte)


if __name__ == "__main__":
    main()