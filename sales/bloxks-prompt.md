<!-- SPDX-License-Identifier: CC-BY-NC-SA-4.0 -->

# Prompt Bloxks — « NEON 8 Mobile »

À coller tel quel dans Bloxks (création de jeu). Un seul bloc, tout est dedans.

---

Crée un endless runner mobile vertical nommé **NEON 8**, style Temple Run simplifié, jouable d'une seule main.

**Gameplay**
- Le joueur avance automatiquement vers le haut de l'écran.
- 3 voies. Swipe gauche/droite pour changer de voie. Swipe vers le haut = saut.
- Deux obstacles : **pyramides roses** (#ff71ce) à éviter en changeant de voie, et **portiques verts** (#05ffa1) : une poutre en hauteur à passer en restant au sol (ne pas sauter).
- Vitesse de départ 260 px/s, +progression jusqu'à 640 px/s. Espacement des obstacles entre 0,9 s et 1,5 s, qui se resserre avec la vitesse.
- Collision = game over. Score = distance en mètres. Record sauvegardé localement.

**Direction artistique**
- Fond sombre #101018, grille au sol en perspective style synthwave.
- Couleurs néon : rose #ff71ce, bleu #01cdfe, vert #05ffa1. Tout est en glow (lueur additive).
- Utilise mes images fournies comme fonds : `bg-portrait-seed12-1170x2532.png`, `bg-portrait-seed34`, `bg-portrait-seed55`, `bg-portrait-seed77`, `bg-portrait-seed91` (défilement parallaxe vertical, une par "monde").
- Icône de l'app : `icon-1024x1024-seed88.png`. Écran d'accueil : `splash-1170x2532.png`.
- Titre **NEON 8** en police néon sur l'écran d'accueil.

**Écrans**
1. Accueil : splash en fond, boutons **JOUER** et **RECORD**.
2. Jeu : score en haut, fin de partie avec score + record + bouton **REJOUER**.
3. Game over : si la pub récompensée est prête, bouton **CONTINUER** (1 seconde d'invincibilité après reprise).

**Sons** : musique synthwave en boucle, bip sur changement de voie, crash sur collision.

---

Notes si Bloxks demande plus :
- Contrôle : swipe (pas de boutons).
- Cible : iOS + Android, portrait uniquement.
- Pas de compte utilisateur, pas de serveur pour la v1.
