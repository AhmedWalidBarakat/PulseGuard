"""
Synthetic run-to-failure sensor data generator.

Real industrial telemetry is almost always proprietary, so this generates a
physics-inspired synthetic dataset instead: a fleet of machine "units", each
monitored by temperature, vibration, and pressure sensors, run from healthy
to failure. Degradation accelerates non-linearly as a unit nears end-of-life,
mirroring real wear patterns (e.g. bearing wear, thermal fatigue).

Deterministic (fixed seed) so anyone cloning the repo gets the same data.
"""

import os

import numpy as np
import pandas as pd

SEED = 42
N_UNITS = 80
MIN_LIFETIME = 120
MAX_LIFETIME = 300
OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "sensor_data.csv")


def simulate_unit(unit_id: int, rng: np.random.Generator) -> pd.DataFrame:
    lifetime = rng.integers(MIN_LIFETIME, MAX_LIFETIME)
    cycles = np.arange(1, lifetime + 1)
    frac = cycles / lifetime  # 0 (new) -> 1 (failure)

    # Degradation accelerates non-linearly near end-of-life.
    wear = frac ** 3

    temperature = 65 + 40 * wear + rng.normal(0, 1.2, lifetime)
    vibration = 0.2 + 3.0 * wear + rng.normal(0, 0.1, lifetime)
    pressure = 100 - 25 * wear + rng.normal(0, 1.0, lifetime)

    # Random per-unit offset so the fleet isn't perfectly homogeneous.
    temperature += rng.normal(0, 2.0)
    vibration += rng.normal(0, 0.15)
    pressure += rng.normal(0, 2.0)

    rul = lifetime - cycles  # remaining useful life, ground truth

    return pd.DataFrame(
        {
            "unit_id": unit_id,
            "cycle": cycles,
            "temperature": temperature,
            "vibration": vibration,
            "pressure": pressure,
            "RUL": rul,
        }
    )


def main():
    rng = np.random.default_rng(SEED)
    units = [simulate_unit(unit_id, rng) for unit_id in range(1, N_UNITS + 1)]
    data = pd.concat(units, ignore_index=True)

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    data.to_csv(OUT_PATH, index=False)
    print(f"Simulated {N_UNITS} units, {len(data)} readings -> {OUT_PATH}")


if __name__ == "__main__":
    main()
