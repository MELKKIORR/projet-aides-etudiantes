# Assistant aides étudiantes

Projet du mineur IA générative (ECE Paris, 2026), parcours Texte.

Assistant qui répond aux questions sur les aides étudiantes (bourses, logement, Crous) à partir des fiches service-public.fr, et qui prépare puis envoie une demande après validation de l'utilisateur.

Le système est construit par niveaux successifs, et chaque niveau est évalué sur le même jeu de test de 40 cas :

| Niveau | Contenu |
|---|---|
| 0 · LLM seul | Un prompt, sans documents ni outils : la référence à battre. |
| 1 · RAG | Découpage des fiches, recherche dense (embeddings), réponse qui cite ses sources, abstention si rien n'est trouvé. |
| 2 · Agent | Boucle d'agent bornée avec des outils décrits par un schéma JSON, confirmation avant toute action qui écrit, règles métier vérifiées par du code. |
| 3 · Extension | RAG avancé : recherche hybride (fusion RRF dense + BM25) puis reranking par un cross-encoder sur 10 candidats. Même agent que le niveau 2 : seule la recherche change. |

## Installation

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Renseigner ensuite la clé d'API dans `.env` (variable `LLM_API_KEY`). Le modèle de génération est `openai/gpt-oss-120b` via l'API Groq (modifiable avec `LLM_MODEL`). Aucune clé n'est versionnée dans le dépôt.

## Corpus et données

Le corpus est constitué des fiches publiques de service-public.fr (bourse sur critères sociaux, aide spécifique ponctuelle, allocation spécifique annuelle, bourses Talents, aide à la mobilité, etc.), téléchargées et nettoyées par `src/build_corpus.py` dans `data/corpus/corpus.jsonl`. Pour le reconstruire (depuis la racine du dépôt, connexion internet requise) :

```
python -m src.build_corpus
```

L'index de recherche est construit au premier lancement puis conservé dans `data/index/`.

Autres données, toutes fictives (aucune donnée personnelle réelle) :

- `data/profils.json` : dossiers d'étudiants fictifs lus par l'agent ;
- `data/bareme_bourse_2026.json` : barème de la bourse utilisé par les règles métier ;
- `data/cv/` : pièces de démonstration.

## Lancer l'application

```
streamlit run app.py
```

L'interface permet de choisir le niveau (0 à 3), affiche la réponse, les sources citées, et les coûts (tokens, durée). Toute action qui écrit (envoi d'une demande) attend la confirmation de l'utilisateur.

## Reproduire les résultats

Les résultats bruts sont dans `results/` (un fichier par niveau) et les traces d'exécution dans `traces/` (JSONL : étapes, outils, arguments, tokens, durée).

Une seule commande réaffiche le tableau à partir des résultats enregistrés, sans appel au LLM et sans clé d'API (les cas déjà évalués sont sautés) :

```
python eval.py
```

La même commande reprend là où elle s'est arrêtée si des cas manquent ou si un niveau n'a pas été évalué (la clé d'API est alors nécessaire). Pour tout recalculer, ajouter `--relancer` : cela consomme des tokens. Options utiles :

| Option | Effet |
|---|---|
| `--niveaux 2 3` | évaluer seulement ces niveaux |
| `--sans-juge` | désactive le juge LLM (exactitude et fidélité jugées par `gpt-oss-20b`, calibré sur 20 cas annotés à la main, actif par défaut) |
| `--relancer` | relance tous les cas, même ceux déjà évalués (par défaut, les cas déjà évalués sans erreur sont sautés) |
| `--ids T01 T02` | seulement ces cas |
| `--pause 3` | pause entre deux appels, pour respecter la limite de débit |
| `--essais 3` | nombre d'essais par tâche (pass^3) |
| `--renoter` | recalcule les scores sans rappeler le LLM |

L'offre gratuite de l'API limite le nombre de tokens par jour : une évaluation complète d'un niveau avec agent peut nécessiter deux jours. La commande reprend là où elle s'est arrêtée.

Scripts complémentaires :

- `comparer_recherche.py` : compare dense, BM25, hybride et hybride + reranking (résultats dans `results/comparaison_recherche.md`).
- `calibrer_juge.py` : mesure l'accord du juge LLM avec des annotations humaines (résultats dans `results/calibration_juge.json`).
- `analyse_diff.py` : compare les réponses de deux niveaux cas par cas et calcule les médianes de latence.
- `regenerer_tableau.py` : régénère `results/tableau.md` à partir des résultats enregistrés.

## Jeu de test

`tests/tests.jsonl` contient 40 cas :

| Type | Nombre | Ce que l'on vérifie |
|---|---|---|
| Réponse dans les documents (D) | 20 | réponse correcte, source citée |
| Réponse absente des documents (A) | 5 | abstention |
| Tâches en plusieurs étapes (T) | 10 | état final vérifié par du code, pass^3 |
| Demandes ambiguës ou hors sujet (M) | 5 | question de précision ou refus |

## Résultats

Voir `results/tableau.md` pour le tableau complet (latence et coûts compris).

| Niveau | Recall@5 | MRR | Exactitude (règles) | Exactitude (juge) | Fidélité | Abstention | Succès tâches | Tokens / requête | Latence médiane (s) |
|---|---|---|---|---|---|---|---|---|---|
| 0 · LLM seul | — | — | 15 % | 15 % | — | 40 % | — | 676 | 0,98 |
| 1 · RAG | 100 % | 1,00 | 95 % | 95 % | 92 % | 100 % | — | 1469 | 0,66 |
| 2 · Agent | 98 % | 0,94 | 95 % | 85 % | 92 % | 80 % | 100 % | 3146 | 1,25 |
| 3 · Extension | 100 % | 1,00 | 90 % | 85 % | 84 % | 100 % | 100 % | 3466 | 3,13 |

La latence est une médiane : quelques appels très lents (jusqu'à 71 s pour un cas du niveau 2) faussent la moyenne.

Chaque cas pèse 5 points pour les questions documentaires et 20 points pour l'abstention : les écarts entre niveaux sont à lire avec prudence (une seule exécution par niveau).

## Structure du dépôt

```
app.py                      interface Streamlit
eval.py                     évaluation des niveaux 0 à 3 et tableau de résultats
calibrer_juge.py            calibration du juge LLM
comparer_recherche.py       comparaison des méthodes de recherche
analyse_diff.py             comparaison de deux niveaux cas par cas
regenerer_tableau.py        recalcul du tableau sans appel au LLM
src/
  build_corpus.py           nettoyage des fiches service-public.fr
  rag_index.py              découpage, embeddings, index dense
  recherche_hybride.py      BM25, fusion RRF, reranking
  level0_llm.py             niveau 0
  level1_rag.py             niveau 1
  level2_agent.py           niveau 2 (boucle d'agent)
  level3_extension.py       niveau 3 (agent + recherche hybride et reranking)
  llm.py                    appel au LLM, mesure des tokens et de la latence
  juge.py                   juge LLM (exactitude, fidélité)
  citations.py              extraction des sources citées
  tools/outils.py           outils de l'agent, classés par effet
  tools/regles_bourse.py    règles métier vérifiées par du code
data/
  corpus/                   fiches service-public.fr (corpus.jsonl)
  index/                    index de recherche
  profils.json              dossiers d'étudiants fictifs
  bareme_bourse_2026.json   barème de la bourse
  cv/                       pièces de démonstration
tests/tests.jsonl           jeu de test (40 cas)
results/                    résultats bruts, tableau, comparaisons
traces/                     traces d'exécution (JSONL)
```

## Sécurité des actions

Les outils de l'agent (`src/tools/outils.py`) sont décrits par un schéma JSON et classés par effet :

| Outil | Effet |
|---|---|
| `rechercher_fiches` | lecture |
| `lire_profil` | lecture |
| `verifier_criteres_bourse` | calcul |
| `calculer_budget` | calcul |
| `rediger_courrier` | génération |
| `envoyer_demande` | écriture, irréversible |

Les règles métier sont vérifiées par du code, et non par le LLM :

- l'agent ne peut lire que le dossier de l'étudiant connecté ;
- une demande ne part pas sans courrier, ni vers un mauvais destinataire ;
- une demande de bourse est bloquée si la vérification des critères échoue (critères, nationalité, points de charge dans `src/tools/regles_bourse.py`) ;
- la même demande n'est jamais envoyée deux fois ;
- `envoyer_demande` n'écrit rien sans la confirmation explicite de l'utilisateur, gérée par la boucle de l'agent. Pendant l'évaluation, un utilisateur simulé répond comme prévu dans chaque cas de test, et l'envoi s'écrit dans un fichier temporaire.

Les erreurs d'outils sont renvoyées au modèle pour qu'il corrige sa demande, et la boucle de l'agent est bornée.

## Limites

- Une seule exécution par niveau sur 20 questions documentaires et 5 cas d'abstention : les petits écarts sont dans le bruit de mesure.
- Le juge d'exactitude a été calibré sur des réponses du niveau 0 ; le juge de fidélité n'a pas été calibré.
- Le Recall@5 est calculé au niveau de la fiche, pas du bloc.
- Les tableaux des fiches sont aplatis en texte, ce qui provoque des erreurs de lecture (par exemple le montant de la bourse à l'échelon 3).
- Les données des étudiants utilisées par l'agent sont fictives.
## Vidéo de démonstration

Fichier : Vidéo .mp4 (durée : 5 min)


## Vidéo de démonstration

Lien : https://youtu.be/I54IpZTghjg (durée : 5 min)

