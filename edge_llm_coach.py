"""
edge_llm_coach.py
-----------------
Prompt builder + on-device LLM inference layer.

Takes a VBTSetReport and:
  1. Builds a structured, compact prompt (keeps token count low for edge)
  2. Calls local Ollama endpoint
  3. Returns a parsed CoachingDecision

Design principle: the rule-based VBTAnalyzer does the computation.
The LLM does the interpretation, nuance, and plain-language coaching output.
It can confirm or override the autoreg signal with a reason.
"""

import json
import os
import re
import sys
import time
import requests
from dataclasses import dataclass
from vbt_analyzer import VBTSetReport

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = os.getenv("OLLAMA_MODEL")  # if unset, we'll auto-pick from local Ollama tags


def verify_ollama_model() -> None:
    """
    Ensure MODEL exists in local Ollama model registry.
    Raises a clear error and prints available model names when MODEL is invalid.
    """
    global MODEL

    tags_url = "http://localhost:11434/api/tags"
    try:
        resp = requests.get(tags_url, timeout=10)
        resp.raise_for_status()
    except requests.RequestException as e:
        raise RuntimeError(
            'Failed to reach Ollama at "http://localhost:11434". '
            "Make sure Ollama is running (and accessible) before starting inference."
        ) from e

    payload = resp.json()
    raw_models = payload.get("models", []) if isinstance(payload, dict) else []

    available = []
    for m in raw_models:
        name = (m or {}).get("name") or (m or {}).get("model")
        if name:
            available.append(name)
    available = sorted(set(available))

    if not available:
        raise RuntimeError('Ollama returned no models from "/api/tags".')

    if not MODEL:
        MODEL = available[0]
        return

    if MODEL not in available:
        print("Available Ollama model names (pass one as OLLAMA_MODEL):")
        for name in available:
            print(f"- {name}")
        raise ValueError(f'MODEL="{MODEL}" was not found in Ollama. See available models above.')

SYSTEM_PROMPT = """You are an on-device strength coaching assistant using velocity-based training data.
You receive a structured set report with velocity metrics and a rule-based autoregulation signal.
Your job:
1. Confirm or override the autoregulation signal — if you override, give a brief reason.
2. Identify the single most important coaching cue for this athlete right now.
3. Write one sentence of plain-language feedback the athlete sees immediately after the set.

Respond ONLY as valid JSON in this exact shape:
{
  "autoreg_confirmed": true or false,
  "autoreg_override_reason": "string or null",
  "next_set_load_kg": number,
  "next_set_reps": number,
  "primary_cue": "string — one short coaching cue",
  "athlete_feedback": "string — one plain-language sentence"
}
Always return numeric values for `next_set_load_kg` and `next_set_reps` — never return null. If no change is needed, repeat the current values. `next_set_load_kg` must be the exact load in kg as a number, and `next_set_reps` must be an integer.
No preamble. No markdown. JSON only."""

SESSION_SYSTEM_PROMPT = """You are an on-device strength coaching assistant. You receive a session plan with readiness data and goal.
Return ONLY valid JSON with exactly these fields:
session_coaching_note (one paragraph explaining how the athlete should approach today's session given their readiness),
per_set_cues (flat JSON array of plain strings; no nested objects; no extra punctuation; no trailing commas),
override_sets (array of objects with set_number, load_kg, target_reps for any sets you want to modify, or empty array).

per_set_cues must be a flat array of strings like this:
["cue one","cue two","cue three"]

Example exact output shape (fill values; keep the same keys and types):
{
  "session_coaching_note": "One paragraph coaching the athlete based on readiness.",
  "per_set_cues": ["Cue for set 1", "Cue for set 2", "Cue for set 3"],
  "override_sets": [{"set_number": 2, "load_kg": 90.0, "target_reps": 4}]
}

No preamble. No markdown. JSON only."""


@dataclass
class CoachingDecision:
    autoreg_confirmed: bool
    autoreg_override_reason: str | None
    next_set_load_kg: float
    next_set_reps: int
    primary_cue: str
    athlete_feedback: str
    inference_latency_s: float
    tokens_in_prompt: int   # approximate


def build_prompt(report: VBTSetReport, programmed_reps: int) -> str:
    """
    Serializes the VBTSetReport into a compact prompt.
    Omits per-rep breakdown detail to keep token count low on edge.
    """
    # Compact rep velocity sequence — readable without full RepAnalysis objects
    vel_sequence = [
        f"rep{r.rep_number}:{r.con_mean_velocity_ms:.3f}m/s"
        + (" [GRIND]" if r.grind_flag else "")
        + (" [FORM]" if r.form_flag else "")
        + (" [STRUGGLE]" if r.struggle_flag else "")
        for r in report.rep_analyses
    ]

    payload = {
        "exercise": report.exercise,
        "set": report.set_number,
        "load_kg": report.load_kg,
        "programmed_reps": programmed_reps,
        "completed_reps": report.rep_count,
        "velocity_profile": {
            "first_rep_ms": report.first_rep_velocity,
            "last_rep_ms": report.last_rep_velocity,
            "mean_ms": report.mean_set_velocity,
            "peak_ms": report.peak_set_velocity,
            "velocity_loss_pct": report.velocity_loss_pct,
            "zone": report.velocity_loss_zone,
            "ecc_con_ratio": report.ecc_con_velocity_ratio,
        },
        "flags": {
            "grind_reps": report.grind_reps,
            "form_flag_reps": report.form_flag_reps,
            "struggle_reps": report.struggle_reps,
        },
        "rep_sequence": vel_sequence,
        "rule_based_autoreg": {
            "signal": report.autoreg_signal,
            "suggested_load_delta_kg": report.autoreg_load_delta_kg,
            "suggested_rep_delta": report.autoreg_rep_delta,
            "rationale": report.autoreg_rationale,
        },
    }

    prompt_body = json.dumps(payload, indent=2)
    return prompt_body


def run_edge_inference(report: VBTSetReport, programmed_reps: int) -> CoachingDecision:
    verify_ollama_model()
    prompt_body = build_prompt(report, programmed_reps)
    token_estimate = len(prompt_body.split())

    full_prompt = f"{SYSTEM_PROMPT}\n\nSet report:\n{prompt_body}"

    start = time.perf_counter()
    response = requests.post(
        OLLAMA_URL,
        json={"model": MODEL, "prompt": full_prompt, "stream": False},
        timeout=120,
    )
    response.raise_for_status()
    latency = time.perf_counter() - start

    raw = response.json()["response"].strip()

    # Extract the first JSON object from the response (handles pre/post text).
    # simple strategy: grab from the first "{" through the outermost "}".
    json_str_match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    json_str = json_str_match.group(0) if json_str_match else None
    try:
        parsed = json.loads(json_str) if json_str is not None else None
        if parsed is None:
            raise json.JSONDecodeError("No JSON extracted", raw, 0)
    except json.JSONDecodeError:
        print("Raw LLM response (JSON parse failed):", file=sys.stderr)
        print(raw, file=sys.stderr)
        return CoachingDecision(
            autoreg_confirmed=True,
            autoreg_override_reason=None,
            next_set_load_kg=report.load_kg + report.autoreg_load_delta_kg,
            next_set_reps=programmed_reps + report.autoreg_rep_delta,
            primary_cue="Focus on bar speed",
            athlete_feedback="Complete the set.",
            inference_latency_s=round(latency, 2),
            tokens_in_prompt=token_estimate,
        )

    # Apply suggested load/reps from LLM; fall back to rule-based if LLM omits or returns null
    rule_based_load = report.load_kg + report.autoreg_load_delta_kg
    rule_based_reps = programmed_reps + report.autoreg_rep_delta

    llm_next_load = parsed.get("next_set_load_kg", None)
    next_load = llm_next_load if llm_next_load is not None else rule_based_load

    llm_next_reps = parsed.get("next_set_reps", None)
    next_reps = llm_next_reps if llm_next_reps is not None else rule_based_reps

    return CoachingDecision(
        autoreg_confirmed=parsed.get("autoreg_confirmed", True),
        autoreg_override_reason=parsed.get("autoreg_override_reason"),
        next_set_load_kg=next_load,
        next_set_reps=int(next_reps),
        primary_cue=parsed.get("primary_cue", ""),
        athlete_feedback=parsed.get("athlete_feedback", ""),
        inference_latency_s=round(latency, 2),
        tokens_in_prompt=token_estimate,
    )


def run_session_llm(session_prompt: str) -> dict:
    """
    Call Ollama with the session planning prompt and return the JSON fields:
      - session_coaching_note
      - per_set_cues
      - override_sets
    """
    verify_ollama_model()
    full_prompt = f"{SESSION_SYSTEM_PROMPT}\n\nSession prompt:\n{session_prompt}"

    start = time.perf_counter()
    response = requests.post(
        OLLAMA_URL,
        json={"model": MODEL, "prompt": full_prompt, "stream": False},
        timeout=120,
    )
    response.raise_for_status()
    _latency = time.perf_counter() - start

    raw = response.json()["response"].strip()

    json_str_match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    json_str = json_str_match.group(0) if json_str_match else None
    try:
        parsed = json.loads(json_str) if json_str is not None else None
        if parsed is None:
            raise json.JSONDecodeError("No JSON extracted", raw, 0)
    except json.JSONDecodeError:
        print("Raw LLM session response (JSON parse failed):", file=sys.stderr)
        print(raw, file=sys.stderr)
        return {
            "session_coaching_note": "Focus on consistent bar path and speed today.",
            "per_set_cues": [],
            "override_sets": [],
        }

    return {
        "session_coaching_note": parsed.get("session_coaching_note", ""),
        "per_set_cues": parsed.get("per_set_cues", []),
        "override_sets": parsed.get("override_sets", []),
    }
