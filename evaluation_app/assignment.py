"""Per-turn arm assignment for the single-screen study setup.

Each round of a ``single`` session draws its recommender independently of every earlier round, with
fixed weights. Weights are set at deploy time (``MLIP_STUDY_ARM_WEIGHTS="stack=0.5,retrieval=0.5"``) or
default to equal weights over the treatment and controls. Each round stores ``describe()`` so a later
change of weights stays analysable. A new policy (blocked, adaptive, ...) only needs ``arms``,
``draw(rng)`` and ``describe()``.
"""

import json
from math import isfinite
from secrets import SystemRandom

from .results import ARMS, TREATMENTS


class Assignment:
    """Independent weighted draw per turn over a treatment and at least one control."""

    def __init__(self, weights):
        weights = dict(weights)
        if not set(weights) <= ARMS:
            raise ValueError(f"Unknown arms in weights: {sorted(set(weights) - ARMS)}")
        if any(not isinstance(w, (int, float)) or not (w > 0 and isfinite(w)) for w in weights.values()):
            raise ValueError("Arm weights must be positive finite numbers.")
        treatment = next((arm for arm in TREATMENTS if arm in weights), None)
        if treatment is None or len(weights) < 2:
            raise ValueError(f"Weights need one of {TREATMENTS} as treatment and at least one control.")
        if treatment == "retrieval" and "stack" in weights:
            raise ValueError("stack cannot control retrieval.")
        total = sum(weights.values())
        self.weights = {arm: weights[arm] / total for arm in sorted(weights)}
        self.treatment = treatment
        self.arms = (treatment, *(arm for arm in self.weights if arm != treatment))

    @classmethod
    def parse(cls, text):
        """``"stack=0.7,retrieval=0.3"`` -> Assignment."""
        weights = {}
        for part in text.split(","):
            if not part.strip():
                continue
            arm, sep, value = part.partition("=")
            if not sep or arm.strip() in weights:
                raise ValueError(f"Expected arm=weight pairs, got {text!r}")
            weights[arm.strip()] = float(value)
        return cls(weights)

    @classmethod
    def from_description(cls, description):
        """Rebuild from ``describe()`` output (JSON text or dict), e.g. a session's stored weights."""
        value = json.loads(description) if isinstance(description, str) else description
        if value.get("policy") != "independent":
            raise ValueError(f"Unknown assignment policy {value.get('policy')!r}")
        return cls(value["weights"])

    @classmethod
    def equal(cls, treatment, controls):
        return cls({arm: 1.0 for arm in (treatment, *controls)})

    def draw(self, rng=None):
        """One arm, independent of any earlier draw."""
        rng = rng or SystemRandom()
        arms = list(self.weights)
        return rng.choices(arms, weights=[self.weights[a] for a in arms], k=1)[0]

    def describe(self):
        return {"policy": "independent", "weights": self.weights}
