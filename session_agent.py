from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Literal

from rep_payload import RepPayload


@dataclass
class AthleteProfile:
    athlete_id: str
    goal: Literal["power", "strength", "endurance"]
    exercises: list[str]  # e.g. ["squat", "bench"]
    one_rm: dict[str, float]  # exercise -> kg
    baseline_warmup_velocity: dict[str, float]  # exercise -> m/s at warmup load
    warmup_load_pct: float  # e.g. 0.50 for 50% 1RM


@dataclass
class ReadinessAssessment:
    exercise: str
    warmup_load_kg: float
    actual_velocity_ms: float
    baseline_velocity_ms: float
    readiness_ratio: float
    classification: Literal[
        "potentiated",
        "normal",
        "mildly_fatigued",
        "fatigued",
        "very_fatigued",
    ]
    load_scale_factor: float  # multiplier to apply to planned loads
    volume_scale_factor: float  # multiplier for sets/reps


@dataclass
class PlannedSet:
    exercise: str
    set_number: int
    load_kg: float
    target_reps: int
    target_velocity_zone: tuple[float, float]  # (min, max) m/s
    coaching_note: str


class SessionAgent:
    def assess_readiness(
        self, profile: AthleteProfile, exercise: str, warmup_rep: RepPayload
    ) -> ReadinessAssessment:
        if exercise not in profile.one_rm:
            raise KeyError(f'Missing one_rm for exercise "{exercise}" in AthleteProfile')
        if exercise not in profile.baseline_warmup_velocity:
            raise KeyError(
                f'Missing baseline_warmup_velocity for exercise "{exercise}" in AthleteProfile'
            )

        baseline_velocity_ms = float(profile.baseline_warmup_velocity[exercise])
        actual_velocity_ms = float(warmup_rep.con_mean_velocity_ms)
        warmup_load_kg = float(profile.warmup_load_pct * profile.one_rm[exercise])

        if baseline_velocity_ms <= 0:
            raise ValueError("baseline_warmup_velocity must be > 0 to compute readiness ratio")

        readiness_ratio = actual_velocity_ms / baseline_velocity_ms

        # Thresholds:
        # - >= 1.05 potentiated: scale 1.05 / 1.0
        # - 0.95-1.04 normal: scale 1.0 / 1.0
        # - 0.88-0.94 mildly_fatigued: scale 0.95 / 0.9
        # - 0.80-0.87 fatigued: scale 0.90 / 0.80
        # - < 0.80 very_fatigued: scale 0.85 / 0.70
        if readiness_ratio >= 1.05:
            classification: ReadinessAssessment["classification"] = "potentiated"
            load_scale_factor = 1.05
            volume_scale_factor = 1.0
        elif 0.95 <= readiness_ratio <= 1.04:
            classification = "normal"
            load_scale_factor = 1.0
            volume_scale_factor = 1.0
        elif 0.88 <= readiness_ratio <= 0.94:
            classification = "mildly_fatigued"
            load_scale_factor = 0.95
            volume_scale_factor = 0.9
        elif 0.80 <= readiness_ratio <= 0.87:
            classification = "fatigued"
            load_scale_factor = 0.90
            volume_scale_factor = 0.80
        else:
            classification = "very_fatigued"
            load_scale_factor = 0.85
            volume_scale_factor = 0.70

        return ReadinessAssessment(
            exercise=exercise,
            warmup_load_kg=warmup_load_kg,
            actual_velocity_ms=actual_velocity_ms,
            baseline_velocity_ms=baseline_velocity_ms,
            readiness_ratio=readiness_ratio,
            classification=classification,
            load_scale_factor=load_scale_factor,
            volume_scale_factor=volume_scale_factor,
        )

    def generate_program(
        self, profile: AthleteProfile, readiness: ReadinessAssessment
    ) -> list[PlannedSet]:
        exercise = readiness.exercise
        if exercise not in profile.one_rm:
            raise KeyError(f'Missing one_rm for exercise "{exercise}" in AthleteProfile')

        # Base programming:
        # power: 5x3 @ 70% 1RM
        # strength: 4x4 @ 80% 1RM
        # endurance: 3x10 @ 60% 1RM
        if profile.goal == "power":
            base_sets, base_reps, load_pct = 5, 3, 0.70
            target_velocity_zone = (0.60, 0.95)
        elif profile.goal == "strength":
            base_sets, base_reps, load_pct = 4, 4, 0.80
            target_velocity_zone = (0.40, 0.70)
        elif profile.goal == "endurance":
            base_sets, base_reps, load_pct = 3, 10, 0.60
            target_velocity_zone = (0.50, 0.85)
        else:
            raise ValueError(f'Unsupported goal: {profile.goal}')

        base_load_kg = float(profile.one_rm[exercise] * load_pct)
        scaled_load_kg = base_load_kg * readiness.load_scale_factor

        scaled_sets = max(1, int(round(base_sets * readiness.volume_scale_factor)))
        # Volume scaling adjusts set count only; reps per set stay fixed to the goal baseline.
        scaled_reps = base_reps

        # Coaching notes are kept simple; the LLM can add finer nuance later.
        if profile.goal == "power":
            note = "Explode with intention; stop the set if speed drops below target minimum."
        elif profile.goal == "strength":
            note = "Brace and drive; keep bar path consistent and maintain speed in-target."
        else:
            note = "Smooth, repeatable reps; manage effort to stay within the velocity window."

        program: list[PlannedSet] = []
        for set_idx in range(1, scaled_sets + 1):
            program.append(
                PlannedSet(
                    exercise=exercise,
                    set_number=set_idx,
                    load_kg=round(scaled_load_kg, 2),
                    target_reps=scaled_reps,
                    target_velocity_zone=target_velocity_zone,
                    coaching_note=note,
                )
            )
        return program

    def build_session_prompt(
        self,
        profile: AthleteProfile,
        readiness: ReadinessAssessment,
        program: list[PlannedSet],
    ) -> str:
        payload = {
            "athlete_goal": profile.goal,
            "readiness_classification": readiness.classification,
            "readiness_ratio": readiness.readiness_ratio,
            "program": [
                {
                    "exercise": s.exercise,
                    "set_number": s.set_number,
                    "load_kg": s.load_kg,
                    "target_reps": s.target_reps,
                    "target_velocity_zone": {"min_m_s": s.target_velocity_zone[0], "max_m_s": s.target_velocity_zone[1]},
                    "coaching_note": s.coaching_note,
                }
                for s in program
            ],
            "llm_instruction": (
                "Return ONLY valid JSON. Output shape: "
                "{"
                '"session_coaching_note": "one paragraph string", '
                '"per_set_cues": ["one short cue string per set"], '
                '"override_sets": [{"set_number": number, "load_kg": number, "target_reps": number}] '
                "or []"
                "}"
            ),
        }
        return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)


if __name__ == "__main__":
    agent = SessionAgent()

    # Simulate a fatigued athlete (readiness ratio ~0.85) for a strength program.
    profile = AthleteProfile(
        athlete_id="demo_001",
        goal="strength",
        exercises=["squat"],
        one_rm={"squat": 100.0},
        baseline_warmup_velocity={"squat": 0.85},  # m/s at warmup load
        warmup_load_pct=0.50,  # warmup at 50% 1RM
    )

    warmup_rep = RepPayload(
        session_id="demo_session",
        set_number=0,
        rep_number=1,
        exercise="squat",
        timestamp_epoch=0.0,
        load_kg=50.0,
        ecc_mean_velocity_ms=0.0,
        ecc_peak_velocity_ms=0.0,
        con_mean_velocity_ms=0.7225,  # 0.7225 / 0.85 = 0.85 readiness ratio
        con_peak_velocity_ms=0.0,
        accel_peak_g=0.0,
        gyro_peak_dps=0.0,
        bar_path_deviation_cm=None,
        tempo_ecc_s=None,
        tempo_con_s=None,
    )

    readiness = agent.assess_readiness(profile, "squat", warmup_rep)
    program = agent.generate_program(profile, readiness)
    prompt = agent.build_session_prompt(profile, readiness, program)

    print("=== Planned Session (demo) ===")
    for s in program:
        print(
            f"Set {s.set_number}: {s.exercise} {s.load_kg}kg x{s.target_reps} "
            f"(v_zone={s.target_velocity_zone[0]:.2f}-{s.target_velocity_zone[1]:.2f} m/s)"
        )

    print("\n=== LLM Prompt JSON (demo) ===")
    print(prompt)

