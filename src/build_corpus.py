"""Télécharge les fiches service-public et les enregistre dans data/corpus/corpus.jsonl."""
import json
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

BASE = "https://www.service-public.gouv.fr/particuliers/vosdroits/"

FICHES = [
    # Bourses et aides financières
    "F12214",  # bourse sur critères sociaux
    "F32456",  # quelles aides peut percevoir un étudiant
    "F33845",  # bourses et aides pour étudiant
    "F1010",   # aide au mérite
    "F17482",  # bourses Talents
    "F18291",  # cumul bourse et emploi
    "F34073",  # aide spécifique ponctuelle (aide d'urgence)
    "F1024",   # allocation spécifique annuelle
    "F986",    # prêt étudiant garanti par l'État
    "F2865",   # coût d'une inscription (CVEC, frais, exonération boursiers)
    "F13278",  # service civique
    "F2326",   # étudiant en situation de handicap
    # Mobilité
    "F380",    # aide à la mobilité internationale
    "F34643",  # aide à la mobilité Parcoursup
    "F34343",  # aide à la mobilité master
    # Logement
    "F31912",  # demander un logement au Crous
    "F1563",   # aide au logement étudiant
    "F12006",  # APL
    "F1280",   # ALS
    "F31864",  # différences APL, ALF, ALS
    "F34661",  # colocation
    "F33453",  # garantie Visale
]

SORTIE = Path("data/corpus/corpus.jsonl")
BLOCS = ["h1", "h2", "h3", "h4", "h5", "p", "li", "tr", "dt", "dd", "div", "section", "br", "table", "ul", "ol"]
A_SUPPRIMER = ["nav", "header", "footer", "script", "style", "form", "aside", "button", "svg"]
DEBUT = "Vérifié le"
FIN = ["Cette page vous a-t-elle été utile", "Je suggère une modification",
       "Questions ? Réponses !", "Qui peut m'aider ?", "Qui peut m’aider ?"]
PARASITES = {"Tout déplier", "Tout replier", "Attention", "À savoir", "Fermer"}


def nettoyer(html: str) -> tuple[str, str]:
    soup = BeautifulSoup(html, "html.parser")
    titre = soup.find("h1").get_text(" ", strip=True) if soup.find("h1") else "Sans titre"
    zone = soup.find("main") or soup.body
    for balise in zone.find_all(A_SUPPRIMER):
        balise.decompose()
    # cellules de tableau séparées par " | ", blocs séparés par des retours à la ligne
    for cellule in zone.find_all(["td", "th"]):
        cellule.append(" | ")
    for bloc in zone.find_all(BLOCS):
        bloc.insert_before("\n")
        bloc.insert_after("\n")
    lignes = []
    for ligne in zone.get_text("").split("\n"):
        ligne = re.sub(r"\s+", " ", ligne).strip().strip("|").strip()
        if ligne and ligne not in PARASITES:
            lignes.append(ligne)
    # on garde le contenu entre "Vérifié le" et le pied de page
    debut = next((i for i, l in enumerate(lignes) if l.startswith(DEBUT)), 0)
    fin = next((i for i, l in enumerate(lignes) if i > debut and any(l.startswith(f) for f in FIN)), len(lignes))
    return titre, titre + "\n" + "\n".join(lignes[debut:fin])


def main():
    SORTIE.parent.mkdir(parents=True, exist_ok=True)
    entetes = {"User-Agent": "Mozilla/5.0 (projet etudiant ECE)"}
    ok, echecs = 0, []
    with SORTIE.open("w", encoding="utf-8") as f:
        for numero in FICHES:
            url = BASE + numero
            try:
                r = requests.get(url, headers=entetes, timeout=20)
                r.raise_for_status()
                titre, texte = nettoyer(r.text)
                doc = {"id": numero, "url": url, "titre": titre, "texte": texte}
                f.write(json.dumps(doc, ensure_ascii=False) + "\n")
                ok += 1
                print(f"OK    {numero:8} {titre} ({len(texte)} caractères)")
            except Exception as e:
                echecs.append(numero)
                print(f"ECHEC {numero:8} {e}")
            time.sleep(1)  # pour ne pas surcharger le site
    print(f"\n{ok} fiches enregistrées dans {SORTIE}, échecs : {echecs or 'aucun'}")


if __name__ == "__main__":
    main()