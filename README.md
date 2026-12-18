# BreakingPoint AI — small live pilot

This is a working, deliberately small test of whether a model follows changing scheduling requirements. It generates feasible scheduling problems, sends a direct prompt and two real multi-turn conversations to **Groq GPT-OSS 20B** and **Gemini 3.8 Flash**, checks each final answer with deterministic code, and saves full transcripts and violations in SQLite. No model output or result is fabricated.

## Set up

Python 3.9 or newer is sufficient. The experiment runner uses only the standard library; the optional local dashboard needs FastAPI and Uvicorn:

```sh
python3 -m pip install -r requirements.txt
cp .env.example .env
```

Add your `GROQ_API_KEY` and `GEMINI_API_KEY` to `.env` (or set them as environment variables). Do not paste keys into chat or commit `.env`. Groq keys are created in the [Groq Console](https://console.groq.com/keys); Gemini keys are created in [Google AI Studio](https://aistudio.google.com/api-keys). Check each account's limits before increasing the call budget: [Groq](https://console.groq.com/docs/rate-limits), [Gemini](https://ai.google.dev/gemini-api/docs/rate-limits). Google [lists Gemini 3.8 Flash text input and output as free-tier eligible](https://aistudio.google.com/docs/pricing#gemini-3.8-flash); actual access depends on the project.

## Run the live experiment

```sh
python3 -m breakingpoint run
```

The default run has 2 seeded problems, 2 providers, 1 repetition, and three paths per problem: direct (1 call), addition (3 calls), revision (4 calls). That is **32 attempted API calls total**, 16 per provider. The runner refuses a plan above `--max-calls`; errors are recorded as errors, not model failures. Change the budget deliberately, for example:

Calls to each provider are spaced by at least 12.5 seconds to reduce free-tier per-minute limit errors. A daily or token quota can still interrupt a run; the partial results stay saved.

```sh
python3 -m breakingpoint run --problems 3 --max-calls 48
```

Use a different model with `--groq-model` or `--gemini-model`. The run stores the requested model and each provider's returned model identifier. All paths use the same seed and final structured constraints. Multi-turn paths send earlier model replies back to the API, so they are actual conversations.

## Inspect results

```sh
python3 -m breakingpoint serve
```

Open <http://127.0.0.1:8000>. You can choose Groq, Gemini, or both and one or two problems in the dashboard, then start the live pilot. This lets you spend fewer calls while checking an account's quota. The dashboard shows each run, path outcome, exact constraint violations, reference solution, final constraints, full conversation, and token counts. For a JSON summary:

```sh
python3 -m breakingpoint report 1
```

Only a **direct pass paired with a multi-turn constraint failure** is called a candidate conversational break. A single candidate is exploratory. Repeat it independently before claiming a reproducible failure. Formatting failures, false infeasibility claims, and API errors remain separate. The generated problems are small and intentionally feasible; results from this pilot do not estimate general model reliability.

If the direct baseline fails or the API rejects it, the runner skips that problem's multi-turn paths because they cannot establish a paired conversational break.

## Design choices

- A seeded generator plants a valid schedule and adds restrictions that preserve feasibility.
- A small exhaustive search proves a solution exists. A separate checker verifies each returned assignment and reports exact violations; it never requires the model to match the search result.
- Requirements have stable IDs. Addition and revision paths apply typed events, and the runner asserts that all paths end with identical structured requirements.
- SQLite keeps runs and full trial evidence locally. The local web app can start the default pilot, but API keys stay server-side and are never sent to the browser.
- The first pilot omits adaptive search, automatic minimization, and extra domains so the initial result can be inspected before scaling.

Official API examples: [Groq chat completions](https://console.groq.com/docs/reasoning), [Gemini generateContent](https://ai.google.dev/gemini-api/docs/text-generation).
