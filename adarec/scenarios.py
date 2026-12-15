"""The five environment settings used in the benchmark."""
from dataclasses import replace

from .env import EnvConfig

STEPS = 20000
SHIFTS = (7000, 14000)

SCENARIOS = {
    "stationary": EnvConfig(),
    "gradual": EnvConfig(gradual_sigma=0.003),
    "abrupt": EnvConfig(shift_steps=SHIFTS),
    "churn": EnvConfig(churn_rate=0.05),
    "all": EnvConfig(gradual_sigma=0.003, shift_steps=SHIFTS, churn_rate=0.05),
}


def get(name, **changes):
    return replace(SCENARIOS[name], **changes)
