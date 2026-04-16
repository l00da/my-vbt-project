"""
run_demo.py
-----------
End-to-end demo: simulate reps → VBT analysis → edge LLM coaching decision.

Usage:
    python run_demo.py                        # default: squat, 100kg, 5 reps
    python run_demo.py bench 80 6             # bench, 80kg, 6 reps
    python run_demo.py squat 120 4 --fatigued # force high fatigue scenario
"""

import sys
import json
import argparse
from rep_payload import simulate_set, Exercise
from vbt_analyzer import VBTAnalyzer
from edge_llm_coach import run_edge_inference


def print_section(title: str):
    print(f"\n{'='*56}")
    print(f"  {title}")
    print(f"{'='*56}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("exercise", nargs="?", default="squat", choices=["squat", "bench"])
    parser.add_argument("load_kg", nargs="?", type=float, default=100.0)
    parser.add_argument("reps", nargs="?", type=int, default=5)
    parser.add_argument("--fatigued", action="store_true",
                        help="Simulate a high-fatigue set with large velocity loss")
    parser.add_argument("--one-rm", type=float, default=None,
                        help="Athlete 1RM in kg (defaults: squat=140, bench=100)")
    args = parser.parse_args()

    default_1rm = {"squat": 140.0, "bench": 100.0}
    one_rm = args.one_rm or default_1rm[args.exercise]
    fatigue_factor = 0.07 if args.fatigued else 0.025

    exercise: Exercise = args.exercise
    load_kg: float = args.load_kg
    programmed_reps: int = args.reps

    # ---------------------------------------------------------------
    # 1. Simulate rep payloads (would be device-emitted in production)
    # ---------------------------------------------------------------
    print_section("1 · SIMULATED REP PAYLOADS")
    reps = simulate_set(
        session_id="sess_demo_001",
        set_number=2,
        exercise=exercise,
        load_kg=load_kg,
        one_rm_kg=one_rm,
        rep_count=programmed_reps,
        fatigue_factor=fatigue_factor,
    )
    for r in reps:
        bar = "■" * int(r.con_mean_velocity_ms * 30)
        print(f"  Rep {r.rep_number:02d}  con:{r.con_mean_velocity_ms:.3f} m/s  "
              f"ecc:{r.ecc_mean_velocity_ms:.3f} m/s  {bar}")

    # ---------------------------------------------------------------
    # 2. VBT analysis (pure computation, no LLM)
    # ---------------------------------------------------------------
    print_section("2 · VBT ANALYSIS (rule-based)")
    analyzer = VBTAnalyzer()
    report = analyzer.analyze_set(reps)

    print(f"  Exercise:          {report.exercise.upper()} @ {report.load_kg}kg")
    print(f"  Velocity loss:     {report.velocity_loss_pct:.1f}% → zone: {report.velocity_loss_zone.upper()}")
    print(f"  First → Last rep:  {report.first_rep_velocity:.3f} → {report.last_rep_velocity:.3f} m/s")
    print(f"  Mean ecc/con ratio:{report.ecc_con_velocity_ratio:.2f}")
    if report.grind_reps:
        print(f"  ⚠ Grind reps:     {report.grind_reps}")
    if report.form_flag_reps:
        print(f"  ⚠ Form flags:     {report.form_flag_reps}")
    if report.struggle_reps:
        print(f"  ⚠ Struggle reps:  {report.struggle_reps}")
    print(f"\n  Rule-based autoreg signal: {report.autoreg_signal.upper()}")
    print(f"  Load delta:        {report.autoreg_load_delta_kg:+.1f} kg")
    print(f"  Rationale:         {report.autoreg_rationale}")

    # ---------------------------------------------------------------
    # 3. Edge LLM — interpret + augment
    # ---------------------------------------------------------------
    print_section("3 · EDGE LLM COACHING DECISION")
    print("  Calling local Ollama... (on-device, no data leaves device)\n")

    try:
        decision = run_edge_inference(report, programmed_reps)
    except Exception as e:
        print(f"  ERROR: Could not reach Ollama.\n  {e}")
        print("\n  Make sure Ollama is running:  ollama serve")
        print("  And model is pulled:          ollama pull llama3.2:1b")
        sys.exit(1)

    confirmed = "✓ CONFIRMED" if decision.autoreg_confirmed else "✗ OVERRIDDEN"
    print(f"  Autoreg signal:    {confirmed}")
    if decision.autoreg_override_reason:
        print(f"  Override reason:   {decision.autoreg_override_reason}")
    print(f"  Next set:          {decision.next_set_load_kg}kg × {decision.next_set_reps} reps")
    print(f"\n  Primary cue:       {decision.primary_cue}")
    print(f"  Athlete feedback:  \"{decision.athlete_feedback}\"")
    print(f"\n  Inference latency: {decision.inference_latency_s}s")
    print(f"  Prompt tokens (approx): {decision.tokens_in_prompt}")
    print(f"  Data left device:  NO")


if __name__ == "__main__":
    main()
