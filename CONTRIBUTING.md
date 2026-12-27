# Contributing to AI Egg Index

Thanks for your interest in contributing! This guide explains exactly how to add questions, providers, and tasks.

---

## Adding a Practical Knowledge Question

Questions live in `benchmarks/practical-knowledge/questions.json`.

**1.** Pick a category: `taxes`, `regulations`, `practical_finance`, or `consumer_rights`.

**2.** Add an entry to that category's array:

```json
{
  "id": "short-descriptive-id",
  "question": "The question a regular person would actually ask",
  "expected_topics": ["topic1", "topic2", "topic3"],
  "verification_source": "Official source (e.g., IRS.gov, DOL.gov)",
  "difficulty": "basic or intermediate"
}
```

**3.** Guidelines:
- Questions should be things real people search for, not trivia
- Include at least 2-3 expected topics the answer should cover
- Verification source must be an official/authoritative site
- Prefer questions with objectively verifiable answers

**4.** Run the eval to test your question:

```bash
export GROQ_API_KEY=your_key
python benchmarks/practical-knowledge/eval.py --model llama-3.1-8b-instant --limit 1
```

---

## Adding a Creative+Technical Task

Tasks live in `benchmarks/creative-technical/prompts.json`.

**1.** Add an entry to the `prompts` array:

```json
{
  "id": "short-descriptive-id",
  "prompt": "The full prompt given to the model",
  "scoring": {
    "code_works": {
      "weight": 0.4,
      "description": "What 'code works' means for this task"
    },
    "meets_requirements": {
      "weight": 0.3,
      "description": "What the requirements are"
    },
    "creative_output": {
      "weight": 0.3,
      "description": "What counts as creative success"
    }
  },
  "difficulty": "easy, intermediate, or hard"
}
```

**2.** Guidelines:
- Tasks should require both working code AND creative constraint
- The prompt should ask for complete, runnable code
- Scoring descriptions should be specific enough for an LLM judge to evaluate
- Test that at least one model can partially succeed (avoid impossible tasks)

---

## Adding a New Free-Tier Provider

Both custom eval scripts (`benchmarks/practical-knowledge/eval.py` and `benchmarks/creative-technical/eval.py`) dispatch through `benchmarks/providers.py`, so you only need to add a provider in one place.

**1.** Confirm the provider has an ongoing free tier (not a credit-only trial; Together AI was removed from `.github/workflows/benchmark.yml` after dropping its standalone free tier).

**2.** Add the provider's Python SDK to `requirements.txt`. Follow the existing convention of importing the SDK inside the wrapper function so other providers continue to work if a dependency is missing.

**3.** Register the provider and add a thin wrapper in `benchmarks/providers.py`:

- Add the lowercase provider key to `SUPPORTED_PROVIDERS`:

```python
SUPPORTED_PROVIDERS = ("groq", "google", "cohere", "huggingface", "acme")
```

- Map the provider key to its API key environment variable in `API_KEY_ENV_VARS`:

```python
API_KEY_ENV_VARS = {
    "groq": "GROQ_API_KEY",
    "google": "GOOGLE_API_KEY",
    "cohere": "COHERE_API_KEY",
    "huggingface": "HF_TOKEN",
    "acme": "ACME_API_KEY",
}
```

- Implement `_call_<provider>(model, prompt, max_tokens, temperature)` returning the response text string (do not catch exceptions here — `call_llm()` converts them into `"ERROR: <ExcType>: <message>"` strings for the judge):

```python
def _call_acme(model, prompt, max_tokens, temperature):
    from acme_sdk import Client

    client = Client(api_key=os.environ["ACME_API_KEY"])
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens,
        temperature=temperature,
    )
    return resp.choices[0].message.content
```

- Add your wrapper to the `dispatcher` dict inside `call_llm()`:

```python
    dispatcher = {
        "groq": _call_groq,
        "google": _call_google,
        "cohere": _call_cohere,
        "huggingface": _call_huggingface,
        "acme": _call_acme,
    }[provider]
```

- *(Optional)* If the provider hits free-tier HTTP 429 / RPM limits, add entries to `_MAX_RETRIES` (bounded retries with backoff capped at `_MAX_BACKOFF_S = 20.0`, protected by `_CIRCUIT_THRESHOLD = 3`) and/or `_MIN_INTERVAL_S` (minimum seconds between calls via `_throttle()`).

**4.** Wire the provider into `.github/workflows/benchmark.yml`:

- Pass the secret under `jobs.benchmark.env`:

```yaml
      ACME_API_KEY: ${{ secrets.ACME_API_KEY }}
```

- Add the `"provider:model"` pair to `PAIRS` and its env var name to `KEY_VAR` in the `Run custom benchmarks across providers` step:

```bash
          PAIRS=(
            "groq:llama-3.1-8b-instant"
            "google:gemini-2.5-flash"
            "cohere:command-r-08-2024"
            "huggingface:meta-llama/Meta-Llama-3-8B-Instruct"
            "acme:acme-model-id"
          )

          declare -A KEY_VAR=(
            [groq]=GROQ_API_KEY
            [google]=GOOGLE_API_KEY
            [cohere]=COHERE_API_KEY
            [huggingface]=HF_TOKEN
            [acme]=ACME_API_KEY
          )
```

- *(Optional)* Only add `"<provider>:<model>"` to `OPENBENCH_PAIRS` if `openbench` / Inspect AI supports remote free-tier inference for that provider without triggering retry storms (Google and HuggingFace are excluded for those reasons).

**5.** Test locally. `GROQ_API_KEY` is always required alongside your new key because the LLM-as-judge uses Groq (`llama-3.3-70b-versatile`):

```bash
pip install -r requirements.txt
export GROQ_API_KEY=your_groq_key
export ACME_API_KEY=your_acme_key

# Run both custom benchmarks with a small limit
python benchmarks/practical-knowledge/eval.py --provider acme --model acme-model-id --limit 1
python benchmarks/creative-technical/eval.py --provider acme --model acme-model-id --limit 1

# (Optional) Verify openbench runner if added to OPENBENCH_PAIRS
python benchmarks/openbench/run.py --provider acme --model acme-model-id --limit 1

# Re-aggregate results into output/latest.json and output/historical.json
python aggregate.py --frontend output/
```

Results are written to `results/YYYY-MM-DD/practical-knowledge-<model>.json` and `results/YYYY-MM-DD/creative-technical-<model>.json` (with `/` and `:` in the model name replaced by `-`).

**6.** Update the **Free-Tier Providers Tested** table in `README.md`, and note in your PR that a maintainer will need to add `ACME_API_KEY` as a GitHub Actions secret for the weekly run.

For standard benchmarks (IFEval, GSM8K), openbench already supports 30+ providers — just set the API key and use the appropriate model string:

```bash
export COHERE_API_KEY=your_key
bench eval ifeval --model cohere/command-r-08-2024 --limit 10
```

---

## Running Benchmarks Locally

### Prerequisites

- Python 3.10+
- A free API key from any supported provider (Groq is easiest: [console.groq.com](https://console.groq.com))

### Custom benchmarks

```bash
pip install -r requirements.txt
export GROQ_API_KEY=your_key

# Practical knowledge (all questions)
python benchmarks/practical-knowledge/eval.py --model llama-3.1-8b-instant

# Creative+technical (all tasks)
python benchmarks/creative-technical/eval.py --model llama-3.1-8b-instant

# With limits for quick testing
python benchmarks/practical-knowledge/eval.py --model llama-3.1-8b-instant --limit 2
```

### Standard benchmarks (via openbench)

```bash
pip install openbench
bench eval ifeval --model groq/llama-3.1-8b-instant --limit 10
bench eval gsm8k --model groq/llama-3.1-8b-instant --limit 10
```

### Aggregating results

After running benchmarks, aggregate into the format the website consumes:

```bash
python aggregate.py
```

This reads from `results/` and writes `latest.json` and `historical.json`.

---

## Submitting Your Contribution

1. Fork the repo
2. Create a branch: `git checkout -b add-my-contribution`
3. Make your changes
4. Test locally (run the relevant eval script)
5. Open a pull request with a brief description of what you added and why
