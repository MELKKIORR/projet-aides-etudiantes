"""Interface Streamlit de l'assistant aides étudiantes.

Lancement : streamlit run app.py
Montre la réponse, les sources citées, le niveau choisi (0 à 3), les coûts et la trace de chaque exécution.
Toute action irréversible (envoi d'une demande) attend un clic de confirmation de l'utilisateur.
"""
import importlib
import json
from datetime import datetime
from pathlib import Path

import streamlit as st

RACINE = Path(__file__).resolve().parent
NOMS = {0: "0 · LLM seul", 1: "1 · RAG", 2: "2 · Agent", 3: "3 · Extension"}
MODULES = {0: "src.level0_llm", 1: "src.level1_rag", 2: "src.level2_agent", 3: "src.level3_extension"}
DISPONIBLES = [n for n, m in MODULES.items() if (RACINE / (m.replace(".", "/") + ".py")).exists()]
PROFILS = {p["id"]: p for p in json.loads((RACINE / "data" / "profils.json").read_text(encoding="utf-8"))}
URLS = {json.loads(l)["id"]: (json.loads(l)["titre"], json.loads(l)["url"])
        for l in (RACINE / "data" / "corpus" / "corpus.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
TRACES_UI = RACINE / "traces" / "interface.jsonl"

st.set_page_config(page_title="Assistant aides étudiantes", layout="wide")


@st.cache_resource
def charger(niveau):
    module = importlib.import_module(MODULES[niveau])
    if hasattr(module, "prechauffer"):
        module.prechauffer()
    return module


def enregistrer_trace(niveau, question, profil_id, sortie):
    TRACES_UI.parent.mkdir(exist_ok=True)
    with TRACES_UI.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"horodatage": datetime.now().isoformat(timespec="seconds"), "niveau": niveau,
                            "question": question, "profil": profil_id, "reponse": sortie.get("reponse"),
                            "sources": sortie.get("sources"), "etapes": sortie.get("etapes"),
                            "tokens_entree": sortie.get("tokens_entree"), "tokens_sortie": sortie.get("tokens_sortie"),
                            "latence_s": sortie.get("latence_s")}, ensure_ascii=False) + "\n")


# ---------------- barre latérale ----------------
with st.sidebar:
    st.header("Réglages")
    niveau = st.radio("Niveau", DISPONIBLES, format_func=lambda n: NOMS[n], index=len(DISPONIBLES) - 1)
    choix = ["aucun"] + list(PROFILS)
    profil_id = st.selectbox("Étudiant connecté (profils fictifs)", choix,
                             format_func=lambda i: "Aucun" if i == "aucun" else f"{i} · {PROFILS[i]['prenom']} ({PROFILS[i]['formation']})")
    profil = None if profil_id == "aucun" else PROFILS[profil_id]
    if niveau < 2:
        st.caption("Les niveaux 0 et 1 ne consultent pas le dossier et n'agissent pas.")

    from src.tools import outils
    st.subheader("Demandes envoyées")
    envois = outils.lire_outbox()
    if envois:
        for e in envois:
            st.write(f"{e['date'][:16]} · {e['etudiant_id']} · {e['type']} → {e['destinataire']}")
    else:
        st.caption("Aucune demande envoyée.")
    if st.button("Vider la boîte d'envoi (démo)"):
        outils.OUTBOX.write_text("[]", encoding="utf-8")
        st.rerun()

st.title("Assistant aides étudiantes")
st.caption("Réponses à partir des fiches service-public.fr. Outil pédagogique : seul le Crous décide des aides.")

if "historique" not in st.session_state:
    st.session_state.historique = []
if "en_attente" not in st.session_state:
    st.session_state.en_attente = None


def afficher(sortie, niv):
    st.markdown(sortie.get("reponse") or "_(pas de réponse)_")
    if sortie.get("sources"):
        st.markdown("**Sources citées**")
        for f in sortie["sources"]:
            titre, url = URLS.get(f, (f, ""))
            st.markdown(f"- [{f} · {titre}]({url})")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Niveau", NOMS[niv])
    c2.metric("Tokens", sortie.get("tokens_entree", 0) + sortie.get("tokens_sortie", 0))
    c3.metric("Latence (s)", sortie.get("latence_s", 0))
    c4.metric("Appels LLM", sortie.get("nb_appels_llm", 1))
    with st.expander("Trace de l'exécution (étapes, outils, arguments, tokens, durée)"):
        st.json(sortie.get("etapes", []))


for ancien in st.session_state.historique:
    with st.chat_message("user"):
        st.write(ancien["question"])
    with st.chat_message("assistant"):
        afficher(ancien["sortie"], ancien["niveau"])

# ---------------- confirmation d'une action irréversible ----------------
action = st.session_state.en_attente
if action:
    st.warning(f"Action irréversible en attente : {action['resume']}")
    with st.expander("Voir le courrier qui sera envoyé", expanded=True):
        st.text(action["courrier"])
    col_oui, col_non = st.columns(2)
    if col_oui.button("Confirmer l'envoi", type="primary"):
        try:  # les règles métier sont vérifiées une seconde fois au moment de l'écriture
            entree = outils.valider_envoi(action["etudiant_id"], action["type"], action["destinataire"],
                                          action["courrier"], action["etudiant_id"])
            res = outils.ecrire_envoi(entree)
            st.success(f"Demande envoyée : {res['type']} → {res['destinataire']}")
        except outils.ErreurOutil as e:
            st.error(f"Envoi refusé : {e}")
        st.session_state.en_attente = None
    if col_non.button("Annuler"):
        st.info("Envoi annulé : rien n'a été envoyé.")
        st.session_state.en_attente = None

# ---------------- nouvelle question ----------------
question = st.chat_input("Posez votre question ou demandez une démarche…")
if question:
    with st.chat_message("user"):
        st.write(question)
    module = charger(niveau)
    with st.chat_message("assistant"):
        with st.spinner("Recherche en cours…"):
            if niveau >= 2:
                attente = {}

                def confirmer(resume, act):  # ne décide pas : l'utilisateur confirmera avec un bouton
                    attente.update({**act, "resume": resume})
                    return None

                sortie = module.repondre(question, profil, confirmer=confirmer)
                st.session_state.en_attente = attente or None
            else:
                sortie = module.repondre(question, profil)
        afficher(sortie, niveau)
    enregistrer_trace(niveau, question, profil_id, sortie)
    st.session_state.historique.append({"question": question, "sortie": sortie, "niveau": niveau})
    if st.session_state.en_attente:
        st.rerun()