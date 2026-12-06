```markdown
# The Code 8

## A Fractal Structure for Unified Physics and Technology

This repository contains the open-source algorithms and technical specifications for the **Code 8**, an 8-dimensional fractal structure based on the golden ratio and SU(3) symmetry.

### 📜 What is the Code 8?

The Code 8 is a mathematical framework that reveals deep connections between fractal geometry, particle physics (SU(3) and the 56 Standard Model particles), quantum error correction ([[8,3,3]] code), and a wide range of technological applications.

### 📂 Repository Contents

- `/algorithms/` – Pseudo-code and Python implementations of core algorithms.
- `/specs/` – Complete technical specifications (PDFs).
- **Full public corpus on Zenodo**: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19569944.svg)](https://doi.org/10.5281/zenodo.19569944)

### 🖼️ Example artworks

Each seed produces a unique, reproducible piece (rendered at 512 px with `code8 art`):

| Seed 42, depth 8 | Seed 777, depth 14 |
|---|---|
| ![Seed 42](examples/seed-42.png) | ![Seed 777](examples/seed-777.png) |
| **Seed 31415, depth 5** | **Seed 1618, depth 10** |
| ![Seed 31415](examples/seed-31415.png) | ![Seed 1618](examples/seed-1618.png) |

### 🏔️ Landscape assets for video games

`code8.landscape` generates **terrain heightmaps** (16-bit grayscale, tileable, importable in Unity/Unreal/Godot) and **2D parallax backgrounds** (layered synthwave mountains, seamless horizontal scrolling) — all seed-reproducible:

```python
from code8 import generate_heightmap, generate_parallax, colorize_heightmap

generate_heightmap("terrain.png", size=1024, seed=42, tileable=True)
generate_parallax("background.png", width=2048, seed=7, n_layers=5)
```

Sample assets in `assets/` (5 ready-to-use 2048 px backgrounds in `assets/backgrounds/`) — sales sheet in [assets/README.md](assets/README.md).

### 🧩 Seamless texture pack

`textures/` contains 6 seamlessly tileable 512 px textures (per-pixel dynamics + periodic initial field, proven by automated test). Generate more with `code8 art --tileable`. See [textures/README.md](textures/README.md).

### 📚 Course

`course/` contains the full plan and all six written chapters of the course « Créer de l'art fractal avec les symétries SU(3) » — from zero to first sold artwork: [course/PLAN.md](course/PLAN.md) · [course/chapitre-01.md](course/chapitre-01.md).

### 💼 Selling it all

Complete product catalogue and go-to-market order: [sales/PRODUCTS.md](sales/PRODUCTS.md). Ready-to-paste itch.io page (FR/EN) with cover and showcase images: [sales/itch-io-page.md](sales/itch-io-page.md).

### 🚀 Publishing to PyPI

See [PUBLISHING.md](PUBLISHING.md): merge the PR, add the `PYPI_API_TOKEN` secret, create a GitHub Release — publication is automated.

### 🎨 Interactive fractal gallery

A live gallery runs entirely in the browser (same algorithm as the package, zero dependencies): [gallery.html](gallery.html) — pick a seed, render, download the PNG. Every seed produces a unique, reproducible artwork.

### 🎮 Showcase game: NEON 8

A playable synthwave runner, also zero-dependency and seed-reproducible: [game.html](game.html). The entire world — 4 parallax mountain ridges, sun position, starfield and every obstacle — is generated live by the Code 8 dynamics (SU(3) evolution + 8×8 frequency lattice + chaos bit stream). Same seed, same world, same obstacles.

Gameplay v2: 3 lanes, double jump, slide, dash charged by orbs (destroys obstacles), combos ×2–×5, shield pickups, 4 obstacle types (pyramids, gates, low bars, dash-only walls), score = distance + orbs. Keys: ←/→ lanes, Space/↑ jump (×2), ↓ slide, Shift dash, P pause, M sound, N new seed. Mobile: swipe, 2nd finger or DASH button.

### 🔍 Provenance verification

Every seed-rendered artwork is **provable**: the verifier re-renders the claimed origin and compares pixel-exactly.

- **Browser works** (gallery lineage): [verify.html](verify.html) — upload the PNG, claim a seed, get a certificate (match %, SHA-256). Unknown seed? A guided 0–999 search finds it.
- **Python works** (`code8-fractal` lineage): `code8 verify --image œuvre.png --seed 42 [--tileable]`, or `--search` to scan seeds.

Verification is intentionally per-implementation (same noise RNG): browser and Python renders differ by the 5% seed noise the chaotic dynamics amplify, so cross-implementation comparison is not meaningful — each engine signs its own works.

### 🏆 Verifiable draws (CODE8-DRAW v1)

Fair giveaways with public proof: the winner is derived from an announced seed via a SHA-256 chain anyone can recompute.

- **Web**: [draw.html](draw.html) — paste participants, set the public seed, draw, share the certificate.
- **CLI**: `code8 draw --names "Alice,Bob,Carla" --seed 4242 --winners 2`
- Web and CLI produce **bit-identical** certificates (spec `CODE8-DRAW v1`, pure SHA-256, no trust required).
- Sales sheet: [sales/draw-service.md](sales/draw-service.md).

### 🌐 Verification API (self-hosted)

The same proof as an HTTP service, for marketplaces and galleries — stdlib only, binds to loopback by default:

```bash
export CODE8_API_TOKEN="your-secret"
code8 serve --port 8077                      # or --token / --host / --rate-limit
```

```bash
# check a claim
curl -H "Authorization: Bearer $CODE8_API_TOKEN" \
     --data-binary @œuvre.png "http://127.0.0.1:8077/verify?seed=42&depth=8"

# find the seed
curl -H "Authorization: Bearer $CODE8_API_TOKEN" \
     --data-binary @œuvre.png "http://127.0.0.1:8077/search?depth=8&max_seed=999"

curl http://127.0.0.1:8077/health
```

Responses are JSON (`verified`, `match_pct`, `seed`, `size`, `depth`, `sha256`, `certificate`). Auth is optional but enforced via bearer token when set; a per-IP rate limit (120 req/min default) and an 8 MB body cap are built in. Do not expose beyond loopback without a token and HTTPS in front.

### 🐍 Python package (`code8-fractal`)

The algorithms are packaged as an installable library with a command-line interface:

```bash
pip install .            # from this repository
```

```python
from code8 import SU3EquivariantLayer, FractalCode8Model, generate_random_bits, generate_art

layer = SU3EquivariantLayer(seed=0)
bits = generate_random_bits(seed=42, num_bits=1024)
generate_art("fractal.png", size=1024, seed=7)
```

```bash
code8 art --size 1024 --seed 7 --out fractal.png   # fractal artwork (PNG)
code8 random --bits 1024 --seed 42                 # pseudo-random bit sequence
code8 demo --epochs 20                             # train the fractal model
```

Modules: `code8.su3` (SU(3)-equivariant layers), `code8.model` (fractal Code 8 model), `code8.generator` (chaos-based random bits), `code8.art` (fractal art renderer, no imaging dependency). Tests: `pip install -e .[dev] && pytest`.

### 💰 Commercial licensing

This project is **dual-licensed**: the public code is free under CC BY-NC-SA 4.0 for research, education and personal use, while **commercial licenses** are sold for business use. See [LICENSE-COMMERCIAL.md](LICENSE-COMMERCIAL.md).

### ⚖️ License

This code is released under the [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license.  
Commercial use is prohibited without explicit permission. See the [LICENSE](LICENSE) file for details.


### 🤝 Contributing

Researchers, engineers, and developers are welcome to validate, use, and extend this work.
```
