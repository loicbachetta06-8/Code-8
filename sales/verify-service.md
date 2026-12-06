# Service de certification Code 8 — fiche commerciale

Le produit : **prouver qu'une image a bien été générée par le moteur Code 8,
avec telle graine** — comparaison pixel-exact, certificat avec SHA-256.
Outil public gratuit (`verify.html` + `code8 verify`) ; le service vend la
valeur au-dessus : certification officielle, registre, et lots volume.

## Pourquoi quelqu'un paierait

1. **Le problème de l'authenticité générative** : les acheteurs d'art
   numérique (galeries, collectionneurs, plateformes) veulent distinguer
   « généré par un processus défini et signé » de « généré au hasard par
   une IA ». Un certificat vérifiable mathématiquement répond à cette
   question — pas une déclaration sur l'honneur.
2. **La revente** : un collectionneur qui revend une pièce fournit le
   certificat + la graine ; l'acheteur re-vérifie en 10 secondes sur la
   page publique. La preuve survit à la revente, donc le certificat
   conserve de la valeur.
3. **Les séries d'artistes** : un artiste qui travaille avec le Code 8
   (voir `course/`) certifie toute sa série d'un coup.

## Offres

| Offre | Contenu | Prix indicatif |
|---|---|---|
| Vérification libre | `verify.html` en ligne, illimité, sans compte | gratuit (acquisition) |
| Certificat signé | PDF signé : image, graine, empreinte, date, lien de vérification | 15–30 € / œuvre |
| Série certifiée | 10–100 œuvres d'un même artiste + page de registre publique | 100–500 € |
| Licence plateforme | API de vérification intégrée (marketplace, galerie en ligne) | sur devis, 500 €+ |

**L'API est prête** : `code8 serve` (HTTP, JSON, token bearer, limite de
débit — voir README). Deux modèles de vente :

- **Self-host sous licence commerciale** : le client exécute
  `code8 serve` chez lui (déploiement Docker en une commande), mise en
  service guidée facturée + maintenance annuelle.
- **API hébergée par vous** : vous l'exploitez sur un petit VPS derrière
  HTTPS, facturation à l'appel ou abonnement mensuel — ne démarrer qu'avec
  un premier client platforme signé.

## Cibles et canaux

- **Artistes génératifs** (marché 2 du catalogue) : ils vendent déjà leurs
  séries ; le certificat augmente la valeur perçue. Canaux : la formation
  (`course/`), Gumroad, réseaux.
- **Galeries / plateformes d'art numérique locales** : pitch = « offrez un
  certificat vérifiable à vos acheteurs ». Contact direct + démo live de
  `verify.html` (le rejet d'une image modifiée est le moment qui vend).
- **Collectionneurs** : via les artistes, pas en direct.

## Arguments honnêtes à utiliser

- « Vérifiable par n'importe qui, gratuitement, pour toujours » — la page
  publique est la promesse : pas de confiance aveugle en nous.
- « Pixel-exact, pas une estimation » — la correspondance est binaire.
- « Chaque implémentation signe ses œuvres » (navigateur ou Python) —
  c'est documenté, pas une limite cachée.
- **À ne pas dire** : « anti-IA », « infalsifiable ». Une œuvre Code 8
  modifiée dans un éditeur est rejetée (démontrable), mais le service ne
  prouve pas qu'une image quelconque n'est pas une IA — il prouve
  l'appartenance au corpus Code 8. Rester exact.

## Démo de vente en 4 gestes (à faire en direct)

1. Générer une œuvre devant le client (galerie, graine au choix).
2. La faire légèrement modifier par le client (recadrage 1 pixel).
3. La passer au vérificateur : **rejeté**.
4. Repasser l'originale : **vérifié, 100 %**, certificat copié.

## Premier jalon (déjà atteint)

`verify.html` (web) + `code8 verify` (CLI) sont opérationnels et testés —
l'offre « certificat signé » ne demande que la mise en forme du PDF et un
moyen de paiement (Gumroad suffit pour démarrer).

Contact : loicbachetta06@gmail.com — © 2026 Loïc Bachetta
Code public : CC BY-NC-SA 4.0 ; certifications et licences sur demande.
