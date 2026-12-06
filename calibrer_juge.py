"""Calibration du juge LLM sur 20 réponses annotées à la main (tests/annotations_juge.jsonl).

Mesure l'accord entre le juge et l'annotation humaine (taux d'accord, matrice de confusion, kappa de Cohen).
Le juge n'est utilisé dans eval.py que si l'accord est suffisant.
Utilisation : python calibrer_juge.py
"""
import json
import time
from pathlib import Path

from src.juge import MODELE_JUGE, juger_exactitude

RACINE = Path(__file__).resolve().parent


def kappa(vp, fp, fn, vn):
    n = vp + fp + fn + vn
    accord = (vp + vn) / n
    hasard = ((vp + fp) * (vp + fn) + (fn + vn) * (fp + vn)) / (n * n)
    return (accord - hasard) / (1 - hasard) if hasard < 1 else 1.0


def main():
    cas = [json.loads(l) for l in (RACINE / "tests" / "annotations_juge.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    vp = fp = fn = vn = 0
    details = []
    for c in cas:
        j = juger_exactitude(c["question"], c["reponse_attendue"], c["reponse"])
        h = c["correct_humain"]
        vp += h and j["correct"]; vn += (not h) and (not j["correct"])
        fp += (not h) and j["correct"]; fn += h and (not j["correct"])
        accord = h == j["correct"]
        details.append({"id": c["id"], "humain": h, "juge": j["correct"], "accord": accord, "justification_juge": j["justification"]})
        print(f"{c['id']:8} humain={h!s:5} juge={j['correct']!s:5} {'ok' if accord else 'DÉSACCORD'}  {j['justification']}")
        time.sleep(2)
    n = len(cas)
    res = {"modele_juge": MODELE_JUGE, "n": n, "accord": (vp + vn) / n, "kappa": round(kappa(vp, fp, fn, vn), 3),
           "matrice": {"juge_correct_humain_correct": vp, "juge_correct_humain_faux": fp,
                       "juge_faux_humain_correct": fn, "juge_faux_humain_faux": vn}, "details": details}
    (RACINE / "results").mkdir(exist_ok=True)
    (RACINE / "results" / "calibration_juge.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nModèle du juge : {MODELE_JUGE}")
    print(f"Accord juge / humain : {res['accord']:.0%} sur {n} cas, kappa de Cohen = {res['kappa']}")
    print("Matrice :", res["matrice"])


if __name__ == "__main__":
    main()