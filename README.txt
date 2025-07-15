prompt-regression-harness
=========================

pytest-style regression testing for prompts.

Define a suite in YAML. Each prompt has assertions about its output:
length bounds, required/banned substrings, regex, JSON validity,
JSON schema, sentiment. Run the suite against any OpenAI-compatible
chat API. Pin a run as a baseline. Subsequent runs are diffed
against it and anything below the similarity threshold is flagged
as a regression.

Stack: Python 3.11+, uv, Typer, httpx, Rich, SQLite, difflib.

Install
-------
    uv sync
    export OPENAI_API_KEY=sk-...

Run
---
    uv run prompt-check run examples/email-subject-lines.yaml
    uv run prompt-check baseline set 1
    uv run prompt-check run examples/email-subject-lines.yaml
    uv run prompt-check history
    uv run prompt-check diff 1 2
    uv run prompt-check report 2 --output json

Config
------
config.toml in the working directory:

    [prompt_check]
    api_base_url = "https://api.openai.com/v1"
    api_key_env = "OPENAI_API_KEY"
    default_model = "gpt-4o-mini"
    concurrency = 3
    similarity_threshold = 0.7
    database_path = ".prompt-check/runs.db"

Suite format
------------
See examples/email-subject-lines.yaml.

Exit codes
----------
0 = all assertions pass, no regressions.
1 = any assertion failure, API error, or regression below threshold.
Drops into CI unchanged.
