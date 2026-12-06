"""Comparaison des méthodes de recherche, sans appeler le LLM (aucun token consommé).

Trois jeux de requêtes, avec pour chaque question les fiches attendues :
- les 20 questions « document » telles qu'elles sont écrites dans tests.jsonl (cas du niveau 1) ;
- les requêtes que l'agent a réellement écrites (relues dans traces/niveau2.jsonl), cas des niveaux 2 et 3 ;
- 20 reformulations en langage courant, sans les mots exacts des fiches (tests/requetes_reformulees.jsonl).
Mesures :
- Recall@5 et MRR au niveau des fiches ;
- Passage@5 : un des 5 blocs envoyés au LLM contient-il vraiment la réponse (mots-clés du cas de test) ?
  C'est plus exigeant : la bonne fiche peut être trouvée sans que le bon passage soit dans les 5 blocs (cas de D12).
- latence de la recherche.
Méthodes : dense (niveaux 1 et 2), BM25, hybride (RRF), hybride + reranking de 10 ou 20 candidats (niveau 3).
Utilisation : python comparer_recherche.py
"""
import json
import statistics
import time
from pathlib import Path

from eval import contient_mots_cles
from src.rag_index import fiches_distinctes
from src.recherche_hybride import rechercher

RACINE = Path(__file__).resolve().parent
METHODES = {"dense": ("dense", 20), "bm25": ("bm25", 20), "hybride": ("hybride", 20),
            "hybride + rerank 10": ("hybride_rerank", 10), "hybride + rerank 20": ("hybride_rerank", 20)}


def requetes_agent() -> dict:
    """Première requête rechercher_fiches de l'agent pour chaque cas, lors de son dernier passage (traces niveau 2)."""
    f = RACINE / "traces" / "niveau2.jsonl"
    req = {}
    if f.exists():
        for l in f.read_text(encoding="utf-8").splitlines():
            t = json.loads(l)
            for e in t.get("etapes", []):
                if e.get("outil") == "rechercher_fiches" and e.get("arguments", {}).get("question"):
                    req[t["id"]] = e["arguments"]["question"]
                    break
    return req


def mesurer(jeu: list[dict], mode: str, k_rerank: int) -> dict:
    recalls, rrs, passages, durees = [], [], [], []
    for c in jeu:
        t0 = time.perf_counter()
        blocs = rechercher(c["requete"], k=20, mode=mode, k_rerank=k_rerank)
        durees.append(time.perf_counter() - t0)
        fiches = fiches_distinctes(blocs, 20)
        recalls.append(sum(1 for s in c["sources_attendues"] if s in fiches[:5]) / len(c["sources_attendues"]))
        rrs.append(next((1 / r for r, f in enumerate(fiches, 1) if f in c["sources_attendues"]), 0.0))
        if c.get("mots_cles"):
            passages.append(contient_mots_cles("\n".join(b["texte"] for b in blocs[:5]), c["mots_cles"]))
    return {"recall@5": statistics.mean(recalls), "mrr": statistics.mean(rrs),
            "passage@5": statistics.mean(passages) if passages else None,
            "latence_ms": 1000 * statistics.mean(durees), "n": len(jeu)}


def main():
    cas = {json.loads(l)["id"]: json.loads(l) for l in (RACINE / "tests" / "tests.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    docs = [c for c in cas.values() if c["type"] == "document"]
    # Passage@5 seulement pour les questions à réponse chiffrée ou datée (pas les oui/non, dont le « non » n'est pas écrit tel quel)
    mc = lambda c: None if c.get("oui_non") else c["mots_cles"]
    agent = requetes_agent()
    reform = [json.loads(l) for l in (RACINE / "tests" / "requetes_reformulees.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    jeux = {
        "questions du jeu de test": [{"requete": c["question"], "sources_attendues": c["sources_attendues"], "mots_cles": mc(c)} for c in docs],
        "requêtes écrites par l'agent": [{"requete": agent[c["id"]], "sources_attendues": c["sources_attendues"], "mots_cles": mc(c)} for c in docs if c["id"] in agent],
        "reformulations courantes": [{"requete": r["question"], "sources_attendues": r["sources_attendues"], "mots_cles": mc(cas[r["id"]])} for r in reform],
    }
    rechercher("préchauffage", mode="hybride_rerank")  # chargement des modèles hors mesure
    pct = lambda v: "—" if v is None else f"{v:.0%}"
    resultats = {}
    lignes = ["| Requêtes | Méthode | Recall@5 | MRR | Passage@5 | Latence recherche (ms) |", "|---|---|---|---|---|---|"]
    for nom, jeu in jeux.items():
        if not jeu:
            continue
        for methode, (mode, k_rerank) in METHODES.items():
            m = mesurer(jeu, mode, k_rerank)
            resultats[f"{nom} / {methode}"] = m
            lignes.append(f"| {nom} ({m['n']}) | {methode} | {pct(m['recall@5'])} | {m['mrr']:.2f} | {pct(m['passage@5'])} | {m['latence_ms']:.0f} |")
            print(lignes[-1])
    (RACINE / "results").mkdir(exist_ok=True)
    (RACINE / "results" / "comparaison_recherche.md").write_text("\n".join(lignes) + "\n", encoding="utf-8")
    (RACINE / "results" / "comparaison_recherche.json").write_text(json.dumps(resultats, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n" + "\n".join(lignes))


if __name__ == "__main__":
    main()