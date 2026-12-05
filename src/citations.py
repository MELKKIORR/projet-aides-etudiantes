"""Extraction des références de fiches citées dans une réponse.

Le modèle n'écrit pas toujours les références de la même façon : [F12214], 【F12214】, [ F12214 ],
[F12214][F1010], [F12214, F1010], parfois avec un espace invisible. On les reconnaît toutes.
"""
import re

INVISIBLES = dict.fromkeys(map(ord, "​‌‍⁠﻿"), None)


def extraire_citations(texte: str) -> list[str]:
    texte = texte.translate(INVISIBLES)
    citees = []
    for groupe in re.findall(r"[\[【]([^\]】]{1,80})[\]】]", texte):
        for ref in re.findall(r"F\d{2,6}", groupe):
            if ref not in citees:
                citees.append(ref)
    return citees