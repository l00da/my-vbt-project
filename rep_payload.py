"""
rep_payload.py
--------------
Canonical per-rep payload schema for squat / bench.
The device partitions reps and emits scalar eccentric velocity values.
This module defines the dataclass schema and a simulated payload generator
for testing without live hardware.
"""

from dataclasses import dataclass, field, asdict
from typing import Optional, Literal
import time
import random
import json

Exercise = Literal["squat", "bench"]


@dataclass
class RepPayload:
    """
    One rep of data as emitted by the edge device after partitioning.
    Accel in g, gyro in dps, velocity in m/s.
    """
    # Identity
    session_id: str
    set_number: int
    rep_number: int
    exercise: Exercise
    timestamp_epoch: float

    # Load
    load_kg: float

    # Eccentric phase — device-computed scalars
    ecc_mean_velocity_ms: float   # mean bar velocity during eccentric
    ecc_peak_velocity_ms: float   # peak (fastest point) during eccentric

    # Concentric phase — device-computed scalars
    con_mean_velocity_ms: float
    con_peak_velocity_ms: float

    # Raw IMU summary scalars (device-averaged over the rep)
    accel_peak_g: float           # peak resultant acceleration magnitude
    gyro_peak_dps: float          # peak resultant angular velocity magnitude

    # Optional device-flagged quality signals
    bar_path_deviation_cm: Optional[float] = None   # lateral deviation, if available
    tempo_ecc_s: Optional[float] = None             # eccentric duration in seconds
    tempo_con_s: Optional[float] = None             # concentric duration in seconds

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)


# ---------------------------------------------------------------------------
# Simulator — generates realistic rep sequences for testing
# ---------------------------------------------------------------------------

# VBT research reference ranges for squat / bench (Weakley et al., Jidovtseff et al.)
_VBT_PROFILES = {
    "squat": {
        # [%1RM_low, %1RM_high] -> [con_mean_low, con_mean_high]
        "velocity_bands": [
            (0.50, 0.60, 0.90, 1.10),   # ~50-60% 1RM
            (0.61, 0.70, 0.70, 0.89),
            (0.71, 0.80, 0.52, 0.69),
            (0.81, 0.90, 0.35, 0.51),
            (0.91, 1.00, 0.20, 0.34),
        ],
        "ecc_con_ratio": (0.55, 0.70),   # ecc velocity ~55-70% of con
        "accel_peak_range": (1.8, 3.2),
        "gyro_peak_range": (40, 120),
    },
    "bench": {
        "velocity_bands": [
            (0.50, 0.60, 0.80, 1.00),
            (0.61, 0.70, 0.60, 0.79),
            (0.71, 0.80, 0.42, 0.59),
            (0.81, 0.90, 0.28, 0.41),
            (0.91, 1.00, 0.15, 0.27),
        ],
        "ecc_con_ratio": (0.45, 0.60),
        "accel_peak_range": (1.4, 2.6),
        "gyro_peak_range": (25, 80),
    },
}


def simulate_set(
    session_id: str,
    set_number: int,
    exercise: Exercise,
    load_kg: float,
    one_rm_kg: float,
    rep_count: int,
    fatigue_factor: float = 0.025,   # velocity drop per rep as fraction
) -> list[RepPayload]:
    """
    Simulate a set of reps with progressive velocity loss (fatigue model).
    fatigue_factor: velocity drops by this fraction per rep (e.g. 0.025 = 2.5%/rep).
    """
    profile = _VBT_PROFILES[exercise]
    pct_1rm = min(load_kg / one_rm_kg, 1.0)

    # Find base velocity range for this load
    con_mean_base = 0.45  # fallback
    for lo, hi, v_lo, v_hi in profile["velocity_bands"]:
        if lo <= pct_1rm <= hi:
            con_mean_base = random.uniform(v_lo, v_hi)
            break

    reps = []
    for rep_num in range(1, rep_count + 1):
        fatigue_multiplier = 1.0 - (fatigue_factor * (rep_num - 1))
        fatigue_multiplier = max(fatigue_multiplier, 0.50)  # floor at 50% velocity

        con_mean = round(con_mean_base * fatigue_multiplier * random.uniform(0.97, 1.03), 3)
        con_peak = round(con_mean * random.uniform(1.15, 1.35), 3)

        ecc_ratio = random.uniform(*profile["ecc_con_ratio"])
        ecc_mean = round(con_mean * ecc_ratio, 3)
        ecc_peak = round(ecc_mean * random.uniform(1.10, 1.25), 3)

        rep = RepPayload(
            session_id=session_id,
            set_number=set_number,
            rep_number=rep_num,
            exercise=exercise,
            timestamp_epoch=time.time() + rep_num * 4.5,
            load_kg=load_kg,
            ecc_mean_velocity_ms=ecc_mean,
            ecc_peak_velocity_ms=ecc_peak,
            con_mean_velocity_ms=con_mean,
            con_peak_velocity_ms=con_peak,
            accel_peak_g=round(random.uniform(*profile["accel_peak_range"]) * fatigue_multiplier, 2),
            gyro_peak_dps=round(random.uniform(*profile["gyro_peak_range"]), 1),
            bar_path_deviation_cm=round(random.uniform(0.5, 4.5) / fatigue_multiplier, 1),
            tempo_ecc_s=round(random.uniform(1.8, 3.2) / fatigue_multiplier, 2),
            tempo_con_s=round(random.uniform(0.8, 1.6) / fatigue_multiplier, 2),
        )
        reps.append(rep)

    return reps
