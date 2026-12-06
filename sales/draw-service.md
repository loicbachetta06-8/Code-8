<!-- SPDX-License-Identifier: CC-BY-NC-SA-4.0 -->

# Tirages prouvables Code 8 — fiche de vente

Produit : service de tirage au sort **prouvable**. Le gagnant dépend d'une graine
publique annoncée à l'avance ; la preuve est une chaîne SHA-256 que tout le monde
peut recalculer (page web `draw.html`, commande `code8 draw`, ou 10 lignes de Python).

## Le problème résolu

Chaque giveaway de streamer / concours de marque attire les mêmes accusations :
« c'est truqué ». Le Code 8 rend l'accusation impossible : la preuve est publique,
recalculable par n'importe qui, indépendamment de l'organisateur.

## Offres

| Formule | Contenu | Prix |
|---|---|---|
| **Tirage simple** | 1 tirage prouvable + certificat + lien de vérification publique | **9 €** |
| **Pack streamer** | 10 tirages + page personnalisée (logo, couleurs) | **49 €** |
| **Concours de marque** | tirage + certificat signé + attestation PDF à conserver | **99–199 €** |
| **API** | intégration `POST /draw` dans un site (via `code8 serve`) | **sur devis, 500 €+** |

## Cibles

1. **Streamers Twitch/YouTube** — giveaways hebdomadaires, besoin récurrent (abonnement possible)
2. **Marques / community managers** — concours Instagram avec obligation de preuve
3. **Associations, lotos, clubs** — transparence exigée par les adhérents
4. **Sites e-commerce** — roue de la fortune avec preuve d'équité (argument marketing)

## Pitch (à copier-coller)

> Ton prochain giveaway, personne ne pourra dire qu'il est truqué.
> La graine est annoncée AVANT, le gagnant est calculé par SHA-256, et tes
> viewers peuvent RECALCULER la preuve eux-mêmes en 30 secondes.
> Tirage prouvable : 9 €. Démonstration : [draw.html]

## Argument clé (honnête)

- Ce n'est pas « notre algorithme est honnête, faites-nous confiance ».
- C'est : « recalculez vous-mêmes » — la confiance n'est pas demandée, elle est **démontrable**.
- La spécification CODE8-DRAW v1 est publique, l'implémentation est open source
  (web + CLI), et les deux donnent bit pour bit le même résultat.

## Workflow par commande

1. Client envoie la liste des participants + la graine (annoncée en public)
2. Lancer `code8 draw --file participants.txt --seed <graine> --winners N`
3. Livrer : gagnant + empreinte du certificat + lien draw.html pour revérification
4. Publier le certificat dans la description du stream / du post

## Démo prête

- Page : `draw.html` (graine du jour préremplie, certificat affiché, snippet de vérification inclus)
- CLI : `code8 draw --names "Alice,Bob,Carla" --seed 4242`
- Preuve croisée : web et CLI produisent la même empreinte (testée).
