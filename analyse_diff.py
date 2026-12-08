import json, statistics as st

def charge(n):
    return {json.loads(l)["id"]: json.loads(l)
            for l in open(f"results/niveau{n}.jsonl", encoding="utf-8")}

r2, r3 = charge(2), charge(3)
for i in ["D02", "D04", "D08", "D12", "D17", "A04", "A05"]:
    for n, r in ((2, r2), (3, r3)):
        c = r[i]
        print(f"--- {i} niveau {n} | blocs={c['blocs_utilises']} | scores={c['scores']}")
        print("   ", c["reponse"][:350].replace("\n", " "))

print("\n=== Latences (médiane / max) par type ===")
for n in (1, 2, 3):
    rows = list(charge(n).values())
    for t in sorted({c["type"] for c in rows}):
        v = [c["latence_s"] for c in rows if c["type"] == t]
        print(n, t, round(st.median(v), 2), round(max(v), 2))

print("\n=== Blocs contenant les montants ===")
from src.rag_index import construire_blocs
for b in construire_blocs():
    txt = " ".join(str(x) for x in b.values())
    for motif in ("3 828", "3828", "3 071", "3071"):
        if motif in txt:
            print(motif, "->", {k: (str(v)[:60]) for k, v in b.items()})