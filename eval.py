"""Évaluation de tous les niveaux sur le même jeu de test (tests/tests.jsonl).

Utilisation :
    python eval.py                 # tous les niveaux disponibles
    python eval.py --niveaux 0     # seulement le niveau 0
    python eval.py --limite 5      # 5 premiers cas, pour tester rapidement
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


def moyenne(valeurs):
    valeurs = [v for v in valeurs if v is not None]
    return statistics.mean(valeurs) if valeurs else None


def evaluer_niveau(niveau: int, cas_liste: list[dict], profils: dict, pause: float, juge: bool = False) -> dict:
    module = importlib.import_module(MODULES_NIVEAUX[niveau])
    if hasattr(module, "prechauffer"):  # chargement du modèle d'embeddings hors mesure de latence
        module.prechauffer()
    DOSSIER_RESULTATS.mkdir(exist_ok=True)
    DOSSIER_TRACES.mkdir(exist_ok=True)
    resultats = []
    with (DOSSIER_RESULTATS / f"niveau{niveau}.jsonl").open("w", encoding="utf-8") as f_res, \
         (DOSSIER_TRACES / f"niveau{niveau}.jsonl").open("w", encoding="utf-8") as f_tr:
        for cas in cas_liste:
            if cas["type"] == "tache" and niveau < 2:
                continue  # les niveaux 0 et 1 ne peuvent pas agir : tâches évaluées à partir du niveau 2
            profil = profils.get(cas.get("profil"))
            try:
                sortie = module.repondre(cas["question"], profil)
                erreur = None
            except Exception as e:  # une erreur ne doit pas arrêter toute l'évaluation
                sortie, erreur = {"reponse": "", "tokens_entree": 0, "tokens_sortie": 0, "latence_s": 0, "etapes": []}, repr(e)
            scores = noter(cas, sortie, niveau, juge)
            ligne = {"id": cas["id"], "type": cas["type"], "question": cas["question"], "reponse": sortie.get("reponse", ""),
                     "sources": sortie.get("sources", []), "sources_recuperees": sortie.get("sources_recuperees", []),
                     "blocs_utilises": sortie.get("blocs_utilises", []), "scores": scores, "erreur": erreur,
                     "tokens": sortie.get("tokens_entree", 0) + sortie.get("tokens_sortie", 0),
                     "latence_s": sortie.get("latence_s", 0)}
            resultats.append(ligne)
            f_res.write(json.dumps(ligne, ensure_ascii=False) + "\n")
            trace = {"horodatage": datetime.now().isoformat(timespec="seconds"), "niveau": niveau, "id": cas["id"],
                     "question": cas["question"], "etapes": sortie.get("etapes", []), "erreur": erreur,
                     "tokens_entree": sortie.get("tokens_entree", 0), "tokens_sortie": sortie.get("tokens_sortie", 0),
                     "latence_s": sortie.get("latence_s", 0)}
            f_tr.write(json.dumps(trace, ensure_ascii=False) + "\n")
            statut = "ERREUR" if erreur else " ".join(f"{k}={v}" for k, v in scores.items())
            print(f"  niveau {niveau} | {cas['id']} | {statut}")
            time.sleep(pause)
    return synthese(niveau, resultats)


def renoter(niveau: int, cas_liste: list[dict], juge: bool = False, pause: float = 0) -> dict:
    """Recalcule les scores à partir des réponses déjà enregistrées, sans rappeler le LLM."""
    par_id = {c["id"]: c for c in cas_liste}
    fichier = DOSSIER_RESULTATS / f"niveau{niveau}.jsonl"
    resultats = [json.loads(l) for l in fichier.read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in resultats:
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
    docs, absents, ambigus = par_type("document"), par_type("absent"), par_type("ambigu")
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
        "erreurs": sum(1 for r in resultats if r["erreur"]),
    }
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
               "Ambigus OK", "Succès tâches", "pass^3", "Tokens / requête", "Latence (s)"]
    noms = {0: "0 · LLM seul", 1: "1 · RAG", 2: "2 · Agent", 3: "3 · Extension"}
    lignes = ["| " + " | ".join(entetes) + " |", "|" + "---|" * len(entetes)]
    for m in syntheses:
        lignes.append("| " + " | ".join([
            noms[m["niveau"]], fmt(m.get("recall@5")), fmt(m.get("mrr"), False), fmt(m["exactitude"]),
            fmt(m.get("exactitude_juge")), fmt(m.get("fidelite")),
            fmt(m.get("source_citee")), fmt(m["abstention"]), fmt(m["fausse_abstention"]), fmt(m["ambigus_ok"]),
            fmt(m.get("succes_taches")), fmt(m.get("pass3")), fmt(m["tokens_par_requete"], False),
            fmt(m["latence_moyenne_s"], False)]) + " |")
    return "\n".join(lignes)


def main():
    parser = argparse.ArgumentParser(description="Évaluation des niveaux 0 à 3")
    parser.add_argument("--niveaux", type=int, nargs="*", default=None)
    parser.add_argument("--limite", type=int, default=None, help="nombre maximum de cas (pour tester)")
    parser.add_argument("--pause", type=float, default=1.0, help="pause entre deux appels (limite de débit)")
    parser.add_argument("--renoter", action="store_true", help="recalcule les scores sans rappeler le LLM")
    parser.add_argument("--juge", action="store_true", help="ajoute l'exactitude et la fidélité jugées par le LLM calibré")
    args = parser.parse_args()

    cas_liste = [json.loads(l) for l in TESTS.read_text(encoding="utf-8").splitlines() if l.strip()]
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
            syntheses.append(evaluer_niveau(n, cas_liste, profils, args.pause, args.juge))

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