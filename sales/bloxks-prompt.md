<!-- SPDX-License-Identifier: CC-BY-NC-SA-4.0 -->

# Prompt Bloxks — « NEON 8 Mobile » v2 (plus d'actions)

Remplace la v1. Jeu plus riche : double saut, dash, orbes, power-ups, combos.

---

Crée un endless runner mobile vertical nommé **NEON 8**, style Temple Run amélioré, jouable d'une seule main.

**Déplacements**
- Le joueur avance automatiquement vers le haut de l'écran.
- 3 voies. Swipe gauche/droite = changer de voie.
- Swipe haut = **saut**. Swipe haut pendant le saut = **double saut**.
- Swipe bas = **tomber vite** au sol + **glissade** (passe sous les barres basses).
- **Bouton DASH** (coin gauche) : charge en frappant des orbes bleus, 3 niveaux. Dash = traverser un obstacle en le détruisant + petit ralenti + flash.

**Obstacles (4 types)**
- **Pyramides roses** (#ff71ce) : éviter en changeant de voie.
- **Portiques verts** (#05ffa1) : poutre en hauteur → passer au sol.
- **Barres basses bleues** (#01cdfe) : glisser dessous (swipe bas).
- **Murs violets** (#b967ff) : seulement détruits par un dash (niveau 2+).

**Collectibles & score**
- **Orbes bleus** en ligne : +10 chacun, chargent le dash.
- **Orbes d'or** : +100, placés dans des chemins risqués.
- **Combo** : orbes rapprochés → multiplicateur ×2, ×3, ×5 (s'affiche à l'écran).
- Score = distance + orbes + combo.

**Power-ups (rares)**
- 🧲 **Aimant** : attire les orbes 8 s.
- 🛡️ **Bouclier** : survit à 1 collision.
- ⏱️ **Slow-mo** : ralentit tout 5 s, écran bleuté.

**Difficulté**
- Vitesse 260→640 px/s, espacement 1,5 s→0,9 s.
- 1 seul type d'obstacle avant 100 m, 2 types avant 300 m, les 4 après.
- Vise : mort à 50–100 m pour un débutant, 500+ m pour un bon joueur.

**Mondes (progression)**
- 5 mondes, un fond par monde (mes images fournies : bg-portrait-seed12/34/55/77/91).
- Débloqués à 100 / 250 / 500 / 800 m. Le monde change les couleurs des néons.

**Direction artistique**
- Fond sombre #101018, grille synthwave en perspective, glow néon partout.
- Icône : `icon-1024x1024-seed88.png`. Splash : `splash-1170x2532.png`.
- Titre **NEON 8** en néon à l'accueil.

**Écrans**
1. Accueil : splash, JOUER, MONDES, RECORD.
2. Jeu : score + combo + jauge de dash en haut.
3. Game over : score, record, ORBES gagnés, REJOUER, CONTINUER (pub récompensée, 1 s d'invincibilité).
4. Mondes : grille des 5, verrouillés jusqu'au score requis.

**Sons** : synthwave en boucle, bip de voie, whoosh de saut, explosion au dash, jingle de power-up.

**Contraintes** : portrait uniquement, iOS + Android, pas de serveur pour la v1.
