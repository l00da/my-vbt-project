"""
vbt_analyzer.py
---------------
Velocity-Based Training analysis layer.

Takes a list of RepPayload objects (a completed set) and computes:
  - Velocity loss % across the set (primary VBT fatigue metric)
  - Per-rep velocity drop flags
  - Form breakdown signals (bar path, tempo asymmetry)
  - Autoregulation recommendation (load/rep adjustment for next set)
  - A structured VBTSetReport for passing to the LLM prompt builder

All thresholds are grounded in published VBT literature:
  Weakley et al. (2021), Jidovtseff et al. (2011), Zourdos et al. (2016)
"""

from dataclasses import dataclass, field
from typing import Optional
from rep_payload import RepPayload, Exercise


# ---------------------------------------------------------------------------
# Thresholds (tunable per exercise / athlete profile)
# ---------------------------------------------------------------------------

# Velocity loss % thresholds that define fatigue zones
# Based on Weakley et al. — >20% loss = meaningful fatigue for strength work
VL_ZONES = {
    "low":      (0,   10),   # fresh, more in the tank
    "moderate": (10,  20),   # productive fatigue range
    "high":     (20,  30),   # approaching failure, caution
    "maximal":  (30, 100),   # at/near failure, stop or deload
}

# Minimum mean concentric velocity before flagging as "grinding"
GRIND_VELOCITY_THRESHOLD = {
    "squat": 0.25,   # m/s
    "bench": 0.18,
}

# Bar path deviation above this = flag form breakdown
BAR_PATH_FLAG_CM = 3.0

# Eccentric duration spike (fatigue slows the lowering phase)
TEMPO_ECC_SPIKE_S = 3.5

# Velocity drop on a single rep that flags it as a "struggle rep"
SINGLE_REP_DROP_THRESHOLD = 0.08   # m/s absolute drop from previous rep


# ---------------------------------------------------------------------------
# Output dataclasses
# ---------------------------------------------------------------------------

@dataclass
class RepAnalysis:
    rep_number: int
    con_mean_velocity_ms: float
    velocity_drop_from_first: float    # absolute drop vs rep 1
    velocity_drop_pct_from_first: float
    drop_from_prev_rep: float          # absolute drop vs previous rep
    grind_flag: bool
    form_flag: bool
    struggle_flag: bool                # large single-rep drop


@dataclass
class VBTSetReport:
    """
    Structured output of the VBT analyzer for one set.
    This is what gets serialized and passed to the LLM.
    """
    session_id: str
    set_number: int
    exercise: Exercise
    load_kg: float
    rep_count: int

    # Velocity profile
    first_rep_velocity: float
    last_rep_velocity: float
    mean_set_velocity: float
    peak_set_velocity: float
    velocity_loss_pct: float           # (first - last) / first * 100
    velocity_loss_zone: str            # low / moderate / high / maximal

    # Eccentric profile
    mean_ecc_velocity: float
    ecc_con_velocity_ratio: float      # ecc/con — drops when fatigued

    # Flags
    grind_reps: list[int]              # rep numbers that hit grind threshold
    form_flag_reps: list[int]          # reps with bar path / tempo flags
    struggle_reps: list[int]           # reps with large single-drop

    # Per-rep breakdown (for detailed prompt context)
    rep_analyses: list[RepAnalysis]

    # Autoregulation signal (rule-based, pre-LLM)
    autoreg_signal: str                # "increase" | "maintain" | "decrease" | "stop"
    autoreg_load_delta_kg: float       # suggested load change for next set
    autoreg_rep_delta: int             # suggested rep change for next set
    autoreg_rationale: str


# ---------------------------------------------------------------------------
# Analyzer
# ---------------------------------------------------------------------------

class VBTAnalyzer:

    def analyze_set(self, reps: list[RepPayload]) -> VBTSetReport:
        if not reps:
            raise ValueError("Cannot analyze an empty set.")

        exercise = reps[0].exercise
        load_kg = reps[0].load_kg
        session_id = reps[0].session_id
        set_number = reps[0].set_number

        con_velocities = [r.con_mean_velocity_ms for r in reps]
        ecc_velocities = [r.ecc_mean_velocity_ms for r in reps]

        first_v = con_velocities[0]
        last_v = con_velocities[-1]
        mean_v = sum(con_velocities) / len(con_velocities)
        peak_v = max(r.con_peak_velocity_ms for r in reps)
        mean_ecc = sum(ecc_velocities) / len(ecc_velocities)
        ecc_con_ratio = mean_ecc / mean_v if mean_v > 0 else 0.0

        vl_pct = ((first_v - last_v) / first_v * 100) if first_v > 0 else 0.0
        vl_zone = self._velocity_loss_zone(vl_pct)

        grind_threshold = GRIND_VELOCITY_THRESHOLD[exercise]

        rep_analyses = []
        grind_reps, form_flag_reps, struggle_reps = [], [], []

        for i, rep in enumerate(reps):
            v = rep.con_mean_velocity_ms
            drop_from_first = first_v - v
            drop_pct = (drop_from_first / first_v * 100) if first_v > 0 else 0.0
            drop_from_prev = (con_velocities[i - 1] - v) if i > 0 else 0.0

            grind = v < grind_threshold
            form = i >= 3 and (
                (rep.bar_path_deviation_cm or 0) > BAR_PATH_FLAG_CM
                or (rep.tempo_ecc_s or 0) > TEMPO_ECC_SPIKE_S
            )
            struggle = i > 0 and drop_from_prev > SINGLE_REP_DROP_THRESHOLD

            if grind:
                grind_reps.append(rep.rep_number)
            if form:
                form_flag_reps.append(rep.rep_number)
            if struggle:
                struggle_reps.append(rep.rep_number)

            rep_analyses.append(RepAnalysis(
                rep_number=rep.rep_number,
                con_mean_velocity_ms=round(v, 3),
                velocity_drop_from_first=round(drop_from_first, 3),
                velocity_drop_pct_from_first=round(drop_pct, 1),
                drop_from_prev_rep=round(drop_from_prev, 3),
                grind_flag=grind,
                form_flag=form,
                struggle_flag=struggle,
            ))

        signal, load_delta, rep_delta, rationale = self._autoregulate(
            vl_pct, vl_zone, grind_reps, form_flag_reps, exercise, load_kg
        )

        return VBTSetReport(
            session_id=session_id,
            set_number=set_number,
            exercise=exercise,
            load_kg=load_kg,
            rep_count=len(reps),
            first_rep_velocity=round(first_v, 3),
            last_rep_velocity=round(last_v, 3),
            mean_set_velocity=round(mean_v, 3),
            peak_set_velocity=round(peak_v, 3),
            velocity_loss_pct=round(vl_pct, 1),
            velocity_loss_zone=vl_zone,
            mean_ecc_velocity=round(mean_ecc, 3),
            ecc_con_velocity_ratio=round(ecc_con_ratio, 3),
            grind_reps=grind_reps,
            form_flag_reps=form_flag_reps,
            struggle_reps=struggle_reps,
            rep_analyses=rep_analyses,
            autoreg_signal=signal,
            autoreg_load_delta_kg=load_delta,
            autoreg_rep_delta=rep_delta,
            autoreg_rationale=rationale,
        )

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _velocity_loss_zone(self, vl_pct: float) -> str:
        for zone, (lo, hi) in VL_ZONES.items():
            if lo <= vl_pct < hi:
                return zone
        return "maximal"

    def _autoregulate(
        self,
        vl_pct: float,
        vl_zone: str,
        grind_reps: list[int],
        form_reps: list[int],
        exercise: Exercise,
        load_kg: float,
    ) -> tuple[str, float, int]:
        """
        Rule-based autoregulation signal.
        Returns (signal, load_delta_kg, rep_delta, rationale).

        This runs before the LLM — the LLM is given this as context
        and can confirm, override, or nuance it.
        """
        load_step = 2.5   # kg increment (standard plate step)

        if form_reps and len(form_reps) >= 2:
            return (
                "stop",
                -load_step * 2,
                -2,
                f"Form breakdown detected on reps {form_reps}. "
                "Stop the set. Reduce load for next set and focus on bar path."
            )

        if vl_zone == "maximal" or (grind_reps and len(grind_reps) >= 2):
            return (
                "decrease",
                -load_step,
                0,
                f"Velocity loss {vl_pct:.1f}% (maximal zone) or multiple grind reps. "
                "Reduce load by one step next set to stay in productive velocity range."
            )

        if vl_zone == "high":
            return (
                "maintain",
                0.0,
                0,
                f"Velocity loss {vl_pct:.1f}% (high zone). "
                "Maintain current load. Monitor next set closely."
            )

        if vl_zone == "moderate":
            return (
                "maintain",
                0.0,
                0,
                f"Velocity loss {vl_pct:.1f}% (moderate zone). "
                "Productive training stimulus. Maintain load."
            )

        # low zone — athlete has capacity remaining
        return (
            "increase",
            load_step,
            0,
            f"Velocity loss only {vl_pct:.1f}% (low zone). "
            f"Athlete has reserve. Consider adding {load_step}kg next set."
        )
