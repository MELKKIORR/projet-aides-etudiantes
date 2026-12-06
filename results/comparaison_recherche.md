| Requêtes | Méthode | Recall@5 | MRR | Passage@5 | Latence recherche (ms) |
|---|---|---|---|---|---|
| questions du jeu de test (20) | dense | 100% | 1.00 | 94% | 72 |
| questions du jeu de test (20) | bm25 | 100% | 0.97 | 94% | 2 |
| questions du jeu de test (20) | hybride | 100% | 1.00 | 94% | 78 |
| questions du jeu de test (20) | hybride + rerank 10 | 100% | 1.00 | 100% | 2213 |
| questions du jeu de test (20) | hybride + rerank 20 | 100% | 1.00 | 100% | 3945 |
| requêtes écrites par l'agent (19) | dense | 97% | 0.95 | 93% | 38 |
| requêtes écrites par l'agent (19) | bm25 | 100% | 0.91 | 93% | 1 |
| requêtes écrites par l'agent (19) | hybride | 100% | 0.95 | 93% | 27 |
| requêtes écrites par l'agent (19) | hybride + rerank 10 | 100% | 1.00 | 93% | 1915 |
| requêtes écrites par l'agent (19) | hybride + rerank 20 | 97% | 1.00 | 93% | 3913 |
| reformulations courantes (20) | dense | 100% | 0.83 | 75% | 74 |
| reformulations courantes (20) | bm25 | 92% | 0.66 | 62% | 2 |
| reformulations courantes (20) | hybride | 98% | 0.91 | 75% | 69 |
| reformulations courantes (20) | hybride + rerank 10 | 98% | 0.86 | 88% | 2039 |
| reformulations courantes (20) | hybride + rerank 20 | 98% | 0.84 | 94% | 4008 |
