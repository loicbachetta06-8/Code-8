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

    p_av = sub.add_parser("avatar", help="generate a deterministic symmetric avatar")
    p_av.add_argument("--size", type=int, default=512)
    p_av.add_argument("--cells", type=int, default=8)
    p_av.add_argument("--depth", type=int, default=8)
    p_av.add_argument("--seed", type=int, default=None)
    p_av.add_argument("--shape", choices=["circle", "square"], default="circle")
    p_av.add_argument("--out", default="code8-avatar.png")

    p_plx = sub.add_parser("parallax", help="generate a layered 2D game background")
    p_plx.add_argument("--width", type=int, default=1024)
    p_plx.add_argument("--height", type=int, default=512)
    p_plx.add_argument("--depth", type=int, default=8)
    p_plx.add_argument("--seed", type=int, default=None)
    p_plx.add_argument("--layers", type=int, default=4)
    p_plx.add_argument("--out", default="code8-parallax.png")

    p_demo = sub.add_parser("demo", help="train the fractal model on dummy data")
    p_demo.add_argument("--epochs", type=int, default=10)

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
    elif args.command == "avatar":
        from .avatar import generate_avatar

        generate_avatar(args.out, size=args.size, cells=args.cells,
                        depth=args.depth, seed=args.seed, shape=args.shape)
        print(f"Saved avatar to {args.out}")
    elif args.command == "demo":
        import numpy as np

        rng = np.random.default_rng(0)
        x = rng.standard_normal((16, 8))
        y = np.tanh(x)
        model = FractalCode8Model(depth=2, hidden_dim=3, lr=0.5, seed=42)
        model.fit(x, y, epochs=args.epochs, verbose=True)


if __name__ == "__main__":
    main()
