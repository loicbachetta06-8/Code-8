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
    elif args.command == "demo":
        import numpy as np

        rng = np.random.default_rng(0)
        x = rng.standard_normal((16, 8))
        y = np.tanh(x)
        model = FractalCode8Model(depth=2, hidden_dim=3, lr=0.5, seed=42)
        model.fit(x, y, epochs=args.epochs, verbose=True)


if __name__ == "__main__":
    main()
