"""
run_session.py
---------------
End-to-end session planner demo:
  profile → readiness → planned session → LLM session coaching → per-set autoreg decisions

No hardware required: uses rep_payload.simulate_set() to generate realistic velocity losses.
"""

from __future__ import annotations

from rep_payload import simulate_set
from vbt_analyzer import VBTAnalyzer
from edge_llm_coach import run_edge_inference, run_session_llm
from session_agent import AthleteProfile, SessionAgent


def run_set_and_autoreg(
    analyzer: VBTAnalyzer,
    agent: SessionAgent,
    profile: AthleteProfile,
    exercise: str,
    set_number: int,
    load_kg: float,
    target_reps: int,
    fatigue_factor: float,
) -> None:
    reps = simulate_set(
        session_id=f"sess_{profile.athlete_id}",
        set_number=set_number,
        exercise=exercise,
        load_kg=load_kg,
        one_rm_kg=profile.one_rm[exercise],
        rep_count=target_reps,
        fatigue_factor=fatigue_factor,
    )
    report = analyzer.analyze_set(reps)
    decision = run_edge_inference(report, programmed_reps=target_reps)

    confirmed = "CONFIRMED" if decision.autoreg_confirmed else "OVERRIDDEN"
    print(
        f"  Set {set_number:02d} autoreg: {confirmed} | "
        f"next: {decision.next_set_load_kg:.1f}kg x {decision.next_set_reps} reps"
    )


if __name__ == "__main__":
    # ---------------------------------------------------------------
    # 1) Hardcoded demo profile
    # ---------------------------------------------------------------
    profile = AthleteProfile(
        athlete_id="demo_001",
        goal="strength",
        exercises=["squat", "bench"],
        one_rm={"squat": 140.0, "bench": 100.0},
        baseline_warmup_velocity={"squat": 0.85, "bench": 0.75},
        warmup_load_pct=0.50,  # 50% 1RM
    )

    agent = SessionAgent()
    analyzer = VBTAnalyzer()

    # ---------------------------------------------------------------
    # 2) Simulate warmup rep for squat
    # ---------------------------------------------------------------
    squat = "squat"
    warmup_load_kg = profile.warmup_load_pct * profile.one_rm[squat]  # 50% 1RM

    warmup_reps = simulate_set(
        session_id=f"sess_{profile.athlete_id}_warmup",
        set_number=0,
        exercise=squat,
        load_kg=warmup_load_kg,
        one_rm_kg=profile.one_rm[squat],
        rep_count=3,
        fatigue_factor=0.04,
    )
    warmup_rep = warmup_reps[0]

    readiness = agent.assess_readiness(profile, squat, warmup_rep)
    print(f"Readiness classification: {readiness.classification}")
    print(f"Readiness ratio: {readiness.readiness_ratio:.3f}")

    # ---------------------------------------------------------------
    # 3) Generate program + build LLM session prompt
    # ---------------------------------------------------------------
    program = agent.generate_program(profile, readiness)
    print("\nFull planned session:")
    for s in program:
        print(
            f"  Set {s.set_number:02d}: {s.exercise} {s.load_kg:.1f}kg "
            f"x{s.target_reps} (v_zone={s.target_velocity_zone[0]:.2f}-{s.target_velocity_zone[1]:.2f} m/s)"
        )

    session_prompt = agent.build_session_prompt(profile, readiness, program)

    # ---------------------------------------------------------------
    # 4) Call edge LLM for session-level coaching
    # ---------------------------------------------------------------
    llm_output = run_session_llm(session_prompt)
    print("\nLLM session coaching note:")
    print(llm_output.get("session_coaching_note", ""))
    print("\nLLM per-set cues:")
    for i, cue in enumerate(llm_output.get("per_set_cues", []), start=1):
        print(f"  Set {i:02d}: {cue}")

    # ---------------------------------------------------------------
    # 5) Simulate each planned set → VBT analysis → edge autoreg
    # ---------------------------------------------------------------
    print("\nPer-set autoreg decisions:")
    for planned_set in program:
        run_set_and_autoreg(
            analyzer=analyzer,
            agent=agent,
            profile=profile,
            exercise=planned_set.exercise,
            set_number=planned_set.set_number,
            load_kg=planned_set.load_kg,
            target_reps=planned_set.target_reps,
            fatigue_factor=0.04,  # keep demo athlete fatigued
        )

