<!-- SPDX-License-Identifier: CC-BY-NC-SA-4.0 -->

# Pochettes d'album Code 8 — offre de vente

Produit : pochette d'album/EP/single générée par le moteur Code 8, **unique et prouvable** (graine + certificat SHA-256 vérifiable avec `code8 verify`).

## Offres

| Formule | Contenu | Prix |
|---|---|---|
| **Single** | 1 pochette 3000×3000 (format streaming), 3 propositions, 1 retouche | **29 €** |
| **EP** | 6 pochettes cohérentes (même univers, graines liées) | **79 €** |
| **Album** | 10 pochettes + visuels réseaux (bannière, Story 1080×1920) | **149 €** |
| **Exclusive** | Graine brûlée après vente : la pochette ne sera JAMAIS régénérée, certificat signé | **+30 €** |

L'argument exclusivité est **vrai** : la graine est vérifiable publiquement, donc
l'acheteur peut prouver que SA pochette correspond à SA graine. C'est la différence
avec les banques d'images et l'IA générique.

## Cibles (où trouver les clients)

1. **Rappeurs / beatmakers indés** — SoundCloud, YouTube, Spotify. Des milliers
   sortent un single par mois, tous besoin d'une pochette.
2. **Labels indés français** — petites structures, budget 50–200 € par sortie.
3. **Producteurs beatstars** — vitrine = leur page BeatStars, besoin visuel constant.
4. **Discords de prod** — serveurs FR « producers », « beatmaking » : poster 1 démo
   gratuite par semaine.

## Texte de prospection (à copier-coller)

### Message direct (DM Discord / Instagram)

> Salut ! Je crée des pochettes d'album génératives, chacune unique avec un
> certificat d'authenticité vérifiable (graine + empreinte SHA-256) — personne
> d'autre n'a la même, et tu peux le prouver. 29 € la pochette 3000×3000,
> 3 propositions au choix. Quelques exemples : [lien album-covers/preview.png]
> Ça t'intéresse pour ton prochain son ?

### Post Fiverr (titre + description)

**Titre** : Je crée une pochette d'album unique et certifiée pour ton single ou EP

**Description** :
> Pochette d'album 100% originale, générée par mon algorithme fractal Code 8
> (open source). Chaque pochette est unique : elle correspond à une « graine »
> vérifiable publiquement avec un certificat SHA-256. Personne d'autre ne peut
> réclamer la même image.
>
> Inclus : 3000×3000 px (Spotify/Deezer/Apple Music), 3 propositions,
> texte artiste + titre intégré, retouche incluse.
>
> Options : pack EP (6 visuels cohérents) +50 €, exclusivité (graine brûlée,
> jamais régénérée) +30 €.

### Post Discord (court)

> 🎨 Pochettes d'album génératives — chaque visuel a une graine unique et un
> certificat vérifiable (SHA-256). Pas une banque d'images, pas de l'IA générique :
> ton visuel est prouvable. 29 €, 3 propositions. Démos dans le thread 👇

## Livraison (workflow par commande)

1. Client envoie : nom d'artiste, titre, ambiance (2–3 mots)
2. Générer 3 graines, composer avec la typo (script `node` node-canvas ou à la main)
3. Exporter 3000×3000 (régénérer le moteur à `--size 3000`)
4. Certificat : `code8 verify --image pochette.png --seed N` → envoyer le PDF/capture
5. Livraison : PNG + certificat + note « graine N, vérifiable ici : … »

## Règles anti-survente (honnêteté)

- Ne PAS promettre « personne ne peut générer ça » — le code est public.
- CE QU'ON promet : la paire (image, graine) est vérifiable et tracée ;
  l'acheteur reçoit une preuve, pas une parole.
- Si le client demande l'exclusivité → ne plus jamais vendre cette graine,
  le noter dans un registre public (fichier `REGISTRE.md` dans le dépôt).

## Démos prêtes

- `sales/album-covers/demo-4242.png`, `demo-8008.png`, `demo-137.png`, `demo-9999.png`
- `sales/album-covers/preview.png` (grille 2×2 pour posts/DM)
- Format démo : 1024×1024 avec typographie — commander = régénérer à 3000×3000.
