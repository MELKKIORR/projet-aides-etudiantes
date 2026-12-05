"""Vérification simplifiée des critères de la bourse sur critères sociaux (BCS) 2026-2027.

Règles métier écrites en Python (et non laissées au LLM), d'après la fiche service-public F12214
et le barème des plafonds de ressources 2026-2027 (data/bareme_bourse_2026.json).
Outil pédagogique : seul le Crous décide réellement de l'attribution.
"""
import json
from pathlib import Path

BAREME = json.loads(Path(__file__).resolve().parents[2].joinpath("data", "bareme_bourse_2026.json").read_text(encoding="utf-8"))
ECHELONS = BAREME["echelons"]  # du moins aidé ("0 bis") au plus aidé ("7")


def points_de_charge(profil: dict) -> int:
    pts_cfg = BAREME["points_de_charge"]
    pts = 2 * profil.get("freres_soeurs_a_charge", 0) + 4 * profil.get("freres_soeurs_etudiants", 0)
    d = profil.get("distance_domicile_familial_km", 0)
    for mini, maxi, valeur in pts_cfg["distance_km"]:
        if d >= mini and (maxi is None or d <= maxi):
            pts += valeur
            break
    if profil.get("handicap_cdaph"):
        pts += pts_cfg["handicap_cdaph"]
    if profil.get("etudiant_aidant"):
        pts += pts_cfg["etudiant_aidant"]
    return min(pts, pts_cfg["maximum"])


def _nationalite_ok(profil: dict) -> tuple[bool, str]:
    nat = profil.get("nationalite", "").lower()
    s = profil.get("situation_nationalite") or {}
    if nat == "française":
        return True, ""
    if s.get("refugie_ou_protection_ofpra"):
        return True, ""
    if s.get("ue_eee_suisse", nat in {"italienne", "espagnole", "allemande", "belge", "portugaise", "suisse"}):
        if s.get("a_travaille_en_france") or s.get("parent_revenus_en_france"):
            return True, ""
        return False, "étudiant européen : il faut avoir travaillé en France ou qu'un parent ait perçu des revenus en France"
    if s.get("titre_de_sejour") and s.get("annees_domicile_france", 0) >= 2 and s.get("annees_foyer_fiscal_france", 0) >= 2:
        return True, ""
    return False, "étudiant étranger : titre de séjour, 2 ans de domicile en France et 2 ans de foyer fiscal en France requis"


def verifier_criteres_bourse(profil: dict) -> dict:
    """Renvoie l'éligibilité, les raisons d'un refus, les points de charge et l'échelon estimé."""
    raisons = []
    cond = BAREME["conditions_simplifiees"]
    age_max = cond["age_max_handicap_cdaph"] if profil.get("handicap_cdaph") else cond["age_max_premiere_demande"]
    if profil.get("age", 0) >= age_max and not profil.get("boursier_actuel"):
        raisons.append(f"âge : il faut avoir moins de {age_max} ans lors de la 1re demande")
    if profil.get("type_formation") != "initiale" or not profil.get("temps_plein", False):
        raisons.append("études : il faut être en formation initiale à temps plein")
    ok, motif = _nationalite_ok(profil)
    if not ok:
        raisons.append("nationalité : " + motif)

    pts = points_de_charge(profil)
    revenu = profil.get("revenu_brut_global_foyer", 0)
    plafonds = BAREME["plafonds_revenu_brut_global"][str(pts)]
    echelon = None
    for e in ECHELONS:  # on garde l'échelon le plus élevé dont le plafond n'est pas dépassé
        if revenu <= plafonds[e]:
            echelon = e
    if echelon is None:
        raisons.append(f"ressources : {revenu} € dépasse le plafond de {plafonds['0 bis']} € pour {pts} points de charge")

    eligible = not raisons
    return {
        "eligible": eligible,
        "raisons_refus": raisons,
        "points_de_charge": pts,
        "revenu_pris_en_compte": revenu,
        "echelon_estime": echelon if eligible else None,
        "montant_annuel_estime": BAREME["montants_annuels"][echelon] if eligible else None,
        "avertissement": BAREME["avertissement"],
    }


if __name__ == "__main__":
    profils = json.loads(Path(__file__).resolve().parents[2].joinpath("data", "profils.json").read_text(encoding="utf-8"))
    for p in profils:
        r = verifier_criteres_bourse(p)
        print(p["id"], p["prenom"], "->", r["eligible"], r["echelon_estime"], r["points_de_charge"], r["raisons_refus"])