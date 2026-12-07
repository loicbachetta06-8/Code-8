"""code8: SU(3)-equivariant fractal neural networks, chaos-based random
bit generator and fractal art renderer, based on the Code 8 structure.

SPDX-License-Identifier: CC-BY-NC-SA-4.0
Copyright (c) 2026 Loïc Bachetta
"""

from .art import generate_art, render, save_png
from .combinatorics import (steiner_blocks, triplets,
                            extended_hamming_codewords, verify)
from .e8 import e8_roots
from .generator import generate_random_bits, get_f, step
from .landscape import (colorize_heightmap, generate_heightmap,
                        generate_parallax, heightmap, parallax)
from .model import FractalCode8Model
from .su3 import SU3EquivariantLayer, gell_mann_matrices

__version__ = "0.1.0"

__all__ = [
    "SU3EquivariantLayer",
    "triplets",
    "steiner_blocks",
    "extended_hamming_codewords",
    "verify",
    "e8_roots",
    "FractalCode8Model",
    "generate_random_bits",
    "gell_mann_matrices",
    "get_f",
    "step",
    "render",
    "save_png",
    "generate_art",
    "heightmap",
    "parallax",
    "generate_heightmap",
    "generate_parallax",
    "colorize_heightmap",
    "__version__",
]
