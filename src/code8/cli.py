"""Command-line interface for code8.

SPDX-License-Identifier: CC-BY-NC-SA-4.0
Copyright (c) 2026 Loïc Bachetta
"""

import argparse

from .art import generate_art
from .generator import generate_random_bits
from .model import FractalCode8Model


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="code8",
        description="Code 8: fractal neural networks, random bits and fractal art.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_art = sub.add_parser("art", help="render a fractal PNG image")
    p_art.add_argument("--size", type=int, default=512)
    p_art.add_argument("--depth", type=int, default=8)
    p_art.add_argument("--seed", type=int, default=None)
    p_art.add_argument("--tileable", action="store_true",
                       help="render a seamlessly tileable texture")
    p_art.add_argument("--out", default="code8-art.png")

    p_rand = sub.add_parser("random", help="generate pseudo-random bits")
    p_rand.add_argument("--bits", type=int, default=1024)
    p_rand.add_argument("--iterations", type=int, default=100)
    p_rand.add_argument("--seed", type=int, default=None)

    p_hm = sub.add_parser("heightmap", help="generate a terrain heightmap (grayscale PNG)")
    p_hm.add_argument("--size", type=int, default=512)
    p_hm.add_argument("--seed", type=int, default=None)
    p_hm.add_argument("--tileable", action="store_true")
    p_hm.add_argument("--bits", type=int, choices=[8, 16], default=16)
    p_hm.add_argument("--out", default="code8-heightmap.png")

    p_plx = sub.add_parser("parallax", help="generate a layered 2D game background")
    p_plx.add_argument("--width", type=int, default=1024)
    p_plx.add_argument("--height", type=int, default=512)
    p_plx.add_argument("--depth", type=int, default=8)
    p_plx.add_argument("--seed", type=int, default=None)
    p_plx.add_argument("--layers", type=int, default=4)
    p_plx.add_argument("--out", default="code8-parallax.png")

    p_demo = sub.add_parser("demo", help="train the fractal model on dummy data")
    p_demo.add_argument("--epochs", type=int, default=10)

    p_ver = sub.add_parser("verify",
                           help="prove an image was rendered by this engine")
    p_ver.add_argument("--image", required=True)
    p_ver.add_argument("--seed", type=int, default=None,
                       help="claimed seed (omit with --search)")
    p_ver.add_argument("--depth", type=int, default=8)
    p_ver.add_argument("--tileable", action="store_true")
    p_ver.add_argument("--search", action="store_true",
                       help="scan seeds 0..max-seed for an exact match")
    p_ver.add_argument("--max-seed", type=int, default=999)

    p_serve = sub.add_parser("serve",
                             help="run the HTTP verification API (loopback by default)")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8077)
    p_serve.add_argument("--token", default=None,
                         help="require 'Authorization: Bearer <token>' "
                              "(default: CODE8_API_TOKEN env)")
    p_serve.add_argument("--rate-limit", type=int, default=120,
                         help="requests per minute per IP")

    p_draw = sub.add_parser("draw",
                            help="verifiable giveaway draw (CODE8-DRAW v1)")
    p_draw.add_argument("--names", default=None,
                        help="comma-separated participant names")
    p_draw.add_argument("--file", default=None,
                        help="text file with one participant per line")
    p_draw.add_argument("--seed", type=int, required=True,
                        help="public seed announced before the draw")
    p_draw.add_argument("--winners", type=int, default=1)

    args = parser.parse_args(argv)

    if args.command == "art":
        generate_art(args.out, size=args.size, depth=args.depth, seed=args.seed,
                     tileable=args.tileable)
        print(f"Saved fractal art to {args.out}")
    elif args.command == "random":
        bits = generate_random_bits(seed=args.seed, iterations=args.iterations,
                                    num_bits=args.bits)
        print("".join(str(b) for b in bits))
    elif args.command == "heightmap":
        from .landscape import generate_heightmap

        generate_heightmap(args.out, size=args.size,
                           seed=args.seed, tileable=args.tileable,
                           bit_depth=args.bits)
        print(f"Saved heightmap to {args.out}")
    elif args.command == "parallax":
        from .landscape import generate_parallax

        generate_parallax(args.out, width=args.width, height=args.height,
                          depth=args.depth, seed=args.seed,
                          n_layers=args.layers)
        print(f"Saved parallax background to {args.out}")
    elif args.command == "verify":
        from .verify import certificate, search_seed, verify_image

        if args.search:
            if args.seed is not None:
                parser.error("--search scans seeds: omit --seed")
            matches = search_seed(args.image, depth=args.depth,
                                  tileable=args.tileable,
                                  max_seed=args.max_seed)
            if not matches:
                print(f"No exact match for seeds 0..{args.max_seed} "
                      f"(depth={args.depth}, tileable={args.tileable}).")
            for res in matches:
                print(certificate(res))
        else:
            if args.seed is None:
                parser.error("--seed is required (or use --search)")
            res = verify_image(args.image, args.seed, depth=args.depth,
                               tileable=args.tileable)
            if res["ok"]:
                print("VERIFIED — provenance confirmed.")
                print(certificate(res))
            else:
                reason = res.get("reason",
                                 f"match {res['match_pct']:.1f} % (pixel-exact expected)")
                print(f"NOT VERIFIED: {reason}")
    elif args.command == "draw":
        from .draw import draw_certificate, draw_winners, normalize_names

        if args.file:
            with open(args.file, encoding="utf-8") as fh:
                raw = fh.read().splitlines()
        elif args.names:
            raw = args.names.split(",")
        else:
            parser.error("--names or --file is required")
        names = normalize_names(raw)
        if len(names) < 2:
            parser.error("at least 2 distinct participants are required")
        winners, digests, _ = draw_winners(names, args.seed, args.winners)
        canonical, fingerprint = draw_certificate(names, args.seed,
                                                  winners, digests)
        print("GAGNANT(S) : " + ", ".join(winners))
        print("Graine publique : " + str(args.seed))
        print("Digests des slots :")
        for d in digests:
            print("  " + d)
        print("Empreinte du certificat : " + fingerprint)
        print(canonical)
    elif args.command == "serve":
        import os

        from .api import serve

        serve(host=args.host, port=args.port,
              token=args.token or os.environ.get("CODE8_API_TOKEN"),
              rate_limit=args.rate_limit)
    elif args.command == "demo":
        import numpy as np

        rng = np.random.default_rng(0)
        x = rng.standard_normal((16, 8))
        y = np.tanh(x)
        model = FractalCode8Model(depth=2, hidden_dim=3, lr=0.5, seed=42)
        model.fit(x, y, epochs=args.epochs, verbose=True)


if __name__ == "__main__":
    main()
