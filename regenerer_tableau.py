import json
import eval as ev

syn = []
for n in (0, 1, 2, 3):
    res = list(ev.charger_resultats(n).values())
    syn.append(ev.synthese(n, res))

texte = ev.tableau(syn)
print(texte)
open("results/tableau.md", "w", encoding="utf-8").write(texte)
json.dump(syn, open("results/syntheses.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)
