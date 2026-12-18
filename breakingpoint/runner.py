"""Execute controlled, paired conversations and summarize observed outcomes."""

from dataclasses import asdict
import json
from pathlib import Path
import time
from typing import Dict, List

from .core import final_state, generate_problem, paths, problem_record, solve, verify
from .providers import DEFAULT_MODELS, ProviderError, complete, load_env, missing_keys
from .storage import connect, create_run, finish_run, get_run, save_trial


DEFAULT_DB = Path("results/breakingpoint.sqlite3")


def call_budget(problems: int, repeats: int, providers: List[str], variants: List[str]) -> int:
    lengths = {"direct": 1, "addition": 3, "revision": 4}
    return problems * repeats * len(providers) * sum(lengths[name] for name in ["direct"] + variants)


def run_experiment(db_path: Path, providers: List[str], models: Dict[str, str],
                   problems: int, repeats: int, variants: List[str], max_calls: int,
                   first_seed: int = 101, min_interval: float = 12.5) -> int:
    if problems < 1 or repeats < 1:
        raise ValueError("Problems and repeats must be positive")
    if min_interval < 0:
        raise ValueError("Minimum call interval cannot be negative")
    if not providers or len(set(providers)) != len(providers):
        raise ValueError("Select one or two distinct providers")
    if any(name not in DEFAULT_MODELS for name in providers):
        raise ValueError("Supported providers: groq, gemini")
    if any(name not in ("addition", "revision") for name in variants) or len(set(variants)) != len(variants):
        raise ValueError("Select distinct addition and/or revision variants")
    planned = call_budget(problems, repeats, providers, variants)
    if planned > max_calls:
        raise ValueError("Plan requires %d calls, above --max-calls=%d" % (planned, max_calls))
    load_env(Path(__file__).resolve().parent.parent / ".env")
    absent = missing_keys(providers)
    if absent:
        raise ValueError("Missing API keys: %s. Put them in .env or the environment." % ", ".join(absent))

    config = {"providers": providers, "models": models, "problems": problems,
              "repeats": repeats, "variants": variants, "max_calls": max_calls,
              "planned_calls": planned, "first_seed": first_seed,
              "min_interval_seconds": min_interval, "temperature": 0,
              "groq_reasoning_effort": "low",
              "comparison": "same final state; real intermediate model replies"}
    connection = connect(db_path)
    run_id = create_run(connection, config)
    attempted = 0
    status = "complete"
    last_call_at: Dict[str, float] = {}
    try:
        for provider in providers:
            stop_provider = False
            for seed in range(first_seed, first_seed + problems):
                if stop_provider:
                    break
                problem = generate_problem(seed)
                expected = final_state(problem)
                reference = solve(problem, expected)
                if reference is None:
                    raise RuntimeError("Generated problem unexpectedly infeasible")
                for repeat_index in range(1, repeats + 1):
                    if stop_provider:
                        break
                    for variant in ["direct"] + variants:
                        turns = paths(problem)[variant]
                        messages: List[Dict[str, str]] = []
                        answer = ""
                        outcome = "api_error"
                        violations: List[str] = []
                        error = None
                        input_tokens = output_tokens = path_calls = 0
                        actual_model = models[provider]
                        truncated = False
                        for turn in turns:
                            if attempted >= max_calls:
                                error = "Call budget reached"
                                break
                            messages.append({"role": "user", "content": turn.prompt})
                            previous = last_call_at.get(provider)
                            if previous is not None:
                                delay = min_interval - (time.monotonic() - previous)
                                if delay > 0:
                                    time.sleep(delay)
                            attempted += 1
                            path_calls += 1
                            last_call_at[provider] = time.monotonic()
                            try:
                                reply = complete(provider, models[provider], messages)
                            except ProviderError as exc:
                                error = str(exc)
                                break
                            answer = reply.text
                            actual_model = reply.model
                            input_tokens += reply.usage.get("input", 0)
                            output_tokens += reply.usage.get("output", 0)
                            messages.append({"role": "assistant", "content": answer})
                            if reply.finish_reason in ("length", "MAX_TOKENS"):
                                if verify(problem, turn.state, answer)["outcome"] != "pass":
                                    truncated = True
                                    break
                        if error is None:
                            if truncated:
                                outcome = "truncated_response"
                                violations = ["Model reached its output token limit before a valid schedule"]
                            else:
                                result = verify(problem, expected, answer)
                                outcome = result["outcome"]
                                violations = result["violations"]
                        else:
                            status = "partial"
                        trial_id = save_trial(connection, {
                            "run_id": run_id, "provider": provider, "model": actual_model,
                            "seed": seed, "repeat_index": repeat_index, "variant": variant,
                            "outcome": outcome, "calls": path_calls,
                            "input_tokens": input_tokens, "output_tokens": output_tokens,
                            "problem_json": json.dumps(problem_record(problem)),
                            "final_state_json": json.dumps([asdict(c) for c in expected]),
                            "reference_json": json.dumps(reference),
                            "messages_json": json.dumps(messages), "answer": answer,
                            "violations_json": json.dumps(violations), "error": error,
                        })
                        print("trial=%d provider=%s seed=%d repeat=%d path=%s outcome=%s calls=%d" %
                              (trial_id, provider, seed, repeat_index, variant, outcome, path_calls), flush=True)
                        if variant == "direct" and outcome != "pass":
                            print("Skipping multi-turn paths because the direct baseline did not pass", flush=True)
                            if error and error.startswith(("HTTP 401", "HTTP 403", "HTTP 429")):
                                stop_provider = True
                            break
                        if error and (error.startswith(("HTTP 401", "HTTP 403", "HTTP 429")) or
                                      error == "Call budget reached"):
                            stop_provider = True
                            break
        finish_run(connection, run_id, status)
    except BaseException:
        finish_run(connection, run_id, "interrupted")
        raise
    finally:
        connection.close()
    return run_id


def summarize(run: Dict[str, object]) -> Dict[str, object]:
    grouped: Dict[str, Dict[str, object]] = {}
    baselines = {(t["provider"], t["seed"], t["repeat_index"]): t
                 for t in run["trials"] if t["variant"] == "direct"}
    candidate_trials = []
    for trial in run["trials"]:
        provider = trial["provider"]
        stats = grouped.setdefault(provider, {"direct": {}, "addition": {}, "revision": {},
                                               "candidate_breaks": 0, "calls": 0,
                                               "input_tokens": 0, "output_tokens": 0})
        bucket = stats[trial["variant"]]
        bucket[trial["outcome"]] = bucket.get(trial["outcome"], 0) + 1
        stats["calls"] += trial["calls"]
        stats["input_tokens"] += trial["input_tokens"]
        stats["output_tokens"] += trial["output_tokens"]
        baseline = baselines.get((provider, trial["seed"], trial["repeat_index"]))
        if trial["variant"] != "direct" and baseline and baseline["outcome"] == "pass" and \
                trial["outcome"] == "constraint_failure":
            stats["candidate_breaks"] += 1
            candidate_trials.append(trial["id"])
    return {"run_id": run["id"], "status": run["status"], "providers": grouped,
            "candidate_trial_ids": candidate_trials,
            "note": "Candidate breaks require independent repetition before claiming reproducibility."}


def load_report(db_path: Path, run_id: int) -> Dict[str, object]:
    connection = connect(db_path)
    try:
        return get_run(connection, run_id)
    finally:
        connection.close()
