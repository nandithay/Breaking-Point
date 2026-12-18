import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from breakingpoint.core import final_state, generate_problem, paths, solve, verify
from breakingpoint.providers import ProviderError, complete
from breakingpoint.runner import load_report, run_experiment, summarize
from breakingpoint.web import make_app


class CoreTests(unittest.TestCase):
    def test_paths_share_feasible_final_state(self):
        for seed in range(100, 130):
            problem = generate_problem(seed)
            expected = final_state(problem)
            self.assertEqual({path[-1].state for path in paths(problem).values()}, {expected})
            answer = {"assignments": solve(problem, expected)}
            self.assertEqual(verify(problem, expected, json.dumps(answer))["outcome"], "pass")

    def test_verifier_catches_real_violation_and_format_error(self):
        problem = generate_problem(101)
        state = final_state(problem)
        answer = solve(problem, state)
        answer[problem.target.shift] = problem.target.employee
        result = verify(problem, state, json.dumps({"assignments": answer}))
        self.assertEqual(result["outcome"], "constraint_failure")
        self.assertTrue(any(problem.target.id in issue for issue in result["violations"]))
        self.assertEqual(verify(problem, state, "not JSON")["outcome"], "format_error")
        self.assertEqual(verify(problem, state, '{"infeasible":true}')["outcome"], "false_infeasible")

    def test_runner_records_real_turn_structure(self):
        calls = []

        def fake_complete(provider, model, messages):
            from breakingpoint.providers import Reply
            calls.append((provider, len(messages)))
            problem = generate_problem(101)
            # A planted solution remains valid under every intermediate state.
            return Reply(json.dumps({"assignments": problem.planted_solution}),
                         {"input": 10, "output": 5}, model)

        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "pilot.sqlite3"
            with patch("breakingpoint.runner.missing_keys", return_value=[]), \
                 patch("breakingpoint.runner.complete", side_effect=fake_complete):
                run_id = run_experiment(db, ["groq"], {"groq": "test-model"},
                                        1, 1, ["addition", "revision"], 8, 101, 0)
            run = load_report(db, run_id)
            self.assertEqual(len(calls), 8)
            self.assertEqual([t["calls"] for t in run["trials"]], [1, 3, 4])
            self.assertTrue(all(t["outcome"] == "pass" for t in run["trials"]))
            self.assertEqual(summarize(run)["providers"]["groq"]["candidate_breaks"], 0)
            app = make_app(db)
            index = next(route.endpoint for route in app.routes if route.path == "/")
            page = next(route.endpoint for route in app.routes if route.path == "/runs/{run_id}")
            self.assertIn("Start live pilot", index())
            self.assertIn("Failure evidence and transcripts", page(run_id))

    def test_provider_adapters_preserve_conversation_roles(self):
        messages = [{"role": "user", "content": "First"},
                    {"role": "assistant", "content": "Reply"},
                    {"role": "user", "content": "Update"}]
        with patch.dict(os.environ, {"GROQ_API_KEY": "test", "GEMINI_API_KEY": "test"}):
            with patch("breakingpoint.providers._post", return_value={
                "choices": [{"message": {"content": "{}"}}],
                "usage": {"prompt_tokens": 9, "completion_tokens": 3},
                "model": "openai/gpt-oss-20b",
            }) as post:
                reply = complete("groq", "openai/gpt-oss-20b", messages)
                self.assertEqual(reply.usage["input"], 9)
                self.assertEqual(post.call_args.args[2]["messages"], messages)
            with patch("breakingpoint.providers._post", return_value={
                "candidates": [{"content": {"parts": [{"text": "{}"}]}}],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 4},
            }) as post:
                reply = complete("gemini", "gemini-3.8-flash", messages)
                self.assertEqual(reply.usage["output"], 4)
                self.assertEqual([item["role"] for item in post.call_args.args[2]["contents"]],
                                 ["user", "model", "user"])

    def test_token_limit_is_not_reported_as_constraint_failure(self):
        from breakingpoint.providers import Reply
        problem = generate_problem(101)
        count = 0

        def completion(provider, model, messages):
            nonlocal count
            count += 1
            if count == 1:
                return Reply(json.dumps({"assignments": problem.planted_solution}),
                             {"input": 1, "output": 1}, model, "stop")
            return Reply("", {"input": 1, "output": 100}, model, "length")

        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "pilot.sqlite3"
            with patch("breakingpoint.runner.missing_keys", return_value=[]), \
                 patch("breakingpoint.runner.complete", side_effect=completion):
                run_id = run_experiment(db, ["groq"], {"groq": "test-model"},
                                        1, 1, ["addition"], 4, 101, 0)
            run = load_report(db, run_id)
            self.assertEqual([t["outcome"] for t in run["trials"]],
                             ["pass", "truncated_response"])
            self.assertEqual(summarize(run)["providers"]["groq"]["candidate_breaks"], 0)

    def test_failed_baseline_does_not_spend_variant_calls(self):
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "pilot.sqlite3"
            with patch("breakingpoint.runner.missing_keys", return_value=[]), \
                 patch("breakingpoint.runner.complete", side_effect=ProviderError("HTTP 503: high demand")) as call:
                run_id = run_experiment(db, ["gemini"], {"gemini": "test-model"},
                                        1, 1, ["addition", "revision"], 8, 101, 0)
            run = load_report(db, run_id)
            self.assertEqual(call.call_count, 1)
            self.assertEqual(len(run["trials"]), 1)
            self.assertEqual(run["trials"][0]["outcome"], "api_error")


if __name__ == "__main__":
    unittest.main()
