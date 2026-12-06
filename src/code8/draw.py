# SPDX-License-Identifier: CC-BY-NC-SA-4.0
"""Tirage au sort prouvable : le gagnant dépend de la graine, la preuve
est une chaîne SHA-256 publique que n'importe qui peut recalculer.

Spécification « CODE8-DRAW v1 » (identique en JS et en Python) :

1. Les noms sont nettoyés (trim), les doublons supprimés (première
   occurrence gardée), l'ordre de saisie est conservé.
2. Pour chaque « slot » s = 0, 1, 2, ... on calcule
   d(s) = SHA256("CODE8-DRAW v1|seed=<seed>|slot=<s>") (32 octets).
3. x = entier non signé des 8 premiers octets de d(s). Pour éviter le
   biais du modulo, on rejette x >= (2**64 // n) * n ; sinon
   index = x % n.
4. Si le participant d'index n'est pas déjà gagnant, il est retenu et le
   digest d(s) est archivé dans la chaîne. Sinon, slot suivant.
5. Le certificat final = SHA256 du JSON canonique (participants, graine,
   gagnants, digests).
"""

from __future__ import annotations

import hashlib
import json


def normalize_names(raw_names):
    """Nettoie une liste de noms : trim, vide supprimé, dédoublonné."""
    names = []
    for raw in raw_names:
        name = str(raw).strip()
        if name and name not in names:
            names.append(name)
    return names


def draw_winners(names, seed, k=1):
    """Tire k gagnants distincts parmi names (déjà normalisés).

    Retourne (winners, digests, rejected_slots) où digests est la chaîne
    des SHA-256 (hex) des slots retenus, dans l'ordre.
    """
    if not names:
        raise ValueError("liste de participants vide")
    n = len(names)
    k = max(1, min(int(k), n))
    limit = (2 ** 64 // n) * n
    winners = []
    digests = []
    slot = 0
    while len(winners) < k:
        digest = hashlib.sha256(
            f"CODE8-DRAW v1|seed={seed}|slot={slot}".encode()
        ).digest()
        x = int.from_bytes(digest[:8], "big")
        if x >= limit:
            slot += 1
            continue
        index = x % n
        if names[index] not in winners:
            winners.append(names[index])
            digests.append(digest.hex())
        slot += 1
    return winners, digests, slot


def draw_certificate(names, seed, winners, digests):
    """Certificat JSON canonique + empreinte SHA-256 globale."""
    payload = {
        "spec": "CODE8-DRAW v1",
        "seed": int(seed),
        "participants": list(names),
        "winners": list(winners),
        "slot_digests": list(digests),
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True,
                           separators=(",", ":"))
    fingerprint = hashlib.sha256(canonical.encode()).hexdigest()
    return canonical, fingerprint
