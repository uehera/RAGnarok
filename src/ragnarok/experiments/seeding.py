"""
Centralized Randomness and Seed Management for RAGnarok (Mission B2).

Provides deterministic seed derivation for independent components, explicit
global seeding across Python, NumPy, and PyTorch (when installed), and
structured reporting of determinism caveats.
"""

from __future__ import annotations

import hashlib
import os
import random
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SeedReport:
    """Structured record of applied seeds and deterministic runtime settings."""

    master_seed: int
    derived_seeds: dict[str, int] = field(default_factory=dict)
    python_seeded: bool = True
    numpy_seeded: bool = False
    torch_seeded: bool = False
    torch_deterministic: bool = False
    caveats: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "master_seed": self.master_seed,
            "derived_seeds": dict(sorted(self.derived_seeds.items())),
            "python_seeded": self.python_seeded,
            "numpy_seeded": self.numpy_seeded,
            "torch_seeded": self.torch_seeded,
            "torch_deterministic": self.torch_deterministic,
            "caveats": list(self.caveats),
        }


class SeedManager:
    """Deterministic master and component-level seed manager."""

    def __init__(self, master_seed: int = 42) -> None:
        if isinstance(master_seed, bool) or not isinstance(master_seed, int):
            raise TypeError("master_seed must be an integer")
        if master_seed < 0 or master_seed >= 2**31:
            raise ValueError("master_seed must be in [0, 2^31 - 1]")
        self.master_seed = master_seed
        self._derived: dict[str, int] = {}

    def derive_seed(self, component: str) -> int:
        """Derive a reproducible 31-bit seed for a named component."""
        name = component.strip()
        if not name:
            raise ValueError("component name must be non-empty")
        digest = hashlib.sha256(f"{self.master_seed}:{name}".encode()).digest()
        derived = int.from_bytes(digest[:8], "big") % (2**31 - 1)
        self._derived[name] = derived
        return derived

    def get_rng(self, component: str) -> random.Random:
        """Return an isolated Python random.Random instance seeded for component."""
        return random.Random(self.derive_seed(component))

    def get_numpy_rng(self, component: str) -> Any:
        """Return an isolated numpy.random.Generator seeded for component."""
        import numpy as np

        return np.random.default_rng(self.derive_seed(component))

    def apply_global_seeds(
        self,
        *,
        components: tuple[str, ...] = ("dataset_sampling", "retrieval", "bootstrap", "raes"),
        deterministic_torch: bool = True,
    ) -> SeedReport:
        """Seed Python, NumPy, and PyTorch (if present) and return a SeedReport."""
        caveats: list[str] = [
            "Bitwise determinism is not guaranteed across different hardware, OS, or library versions."
        ]
        if os.environ.get("PYTHONHASHSEED") != str(self.master_seed):
            caveats.append(
                "PYTHONHASHSEED was not set to master_seed prior to interpreter startup; "
                "set iteration order must not be relied upon."
            )

        random.seed(self.master_seed)

        numpy_seeded = False
        try:
            import numpy as np

            np.random.seed(self.master_seed)
            numpy_seeded = True
        except Exception:
            caveats.append("NumPy unavailable; numpy.random was not seeded.")

        torch_seeded = False
        torch_deterministic = False
        try:
            import torch

            torch.manual_seed(self.master_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self.master_seed)
            torch_seeded = True
            if deterministic_torch:
                torch.use_deterministic_algorithms(True, warn_only=True)
                torch_deterministic = True
        except Exception:
            pass

        for comp in components:
            self.derive_seed(comp)

        return SeedReport(
            master_seed=self.master_seed,
            derived_seeds=dict(sorted(self._derived.items())),
            python_seeded=True,
            numpy_seeded=numpy_seeded,
            torch_seeded=torch_seeded,
            torch_deterministic=torch_deterministic,
            caveats=caveats,
        )
