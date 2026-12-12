# MBPP Code Generator — web app for a GRPO-trained code model

A small web application where you **describe a Python function in plain English and a language model that we
fine-tuned with reinforcement learning (GRPO) writes it**. Optionally the app runs your `assert` tests against the
generated code in a sandbox and shows how many pass.

This is **Part B** of *GenAI Lab 04 — Reinforcement Learning for LLMs* (Univ. Kasdi Merbah – Ouargla).
Part A (training notebook) fine-tuned `Qwen/Qwen2.5-Coder-0.5B-Instruct` with GRPO + LoRA on the MBPP benchmark,
using **the fraction of unit tests passed** as the reward. This repository serves that trained model.

> **Demo video:** _add the link here_ · **Model on the Hub:** _https://huggingface.co/your-username/qwen2.5-coder-0.5b-grpo-mbpp_

## Features

* Plain-English task description + optional example `assert` test(s) → generated Python function.
* The model runs **locally** (CPU or CUDA GPU). No external API, no paid service.
* Optional **"run my asserts"**: the generated code is executed in a sandboxed subprocess (same harness as the RL reward) and the result is shown as `passed / total`.
* Loading and error states, input validation (client and server), copy-to-clipboard, example prompts, dark/light theme, responsive layout.
* Shows only what the model really produces: the code, the raw answer, token count, latency and device. The model has no confidence score, so none is shown.
* The model is loaded **once** at startup; if the checkpoint is missing the app still starts and explains how to fix it.

## How it works

```
Browser (static HTML/CSS/JS)
   │  POST /api/generate  {description, example_tests, run_tests}
   ▼
FastAPI  ── validates input (pydantic) ── builds the *training-format* chat prompt (app/prompting.py)
   │
   ▼
CodeGenerator (app/inference.py) ── trained model, greedy decoding, same settings as the Part A evaluation
   │  raw answer
   ▼
extract_code ── first fenced ```python block ──►  (optional) sandbox runs the asserts (app/sandbox.py)
   │
   ▼
JSON result → rendered in the page
```

Two details matter for fidelity with the training:

* The prompt is **identical to the training prompt** (system message, task text, *one* example test, same instructions). Only the first assert is shown to the model; all asserts are used when you tick "run my asserts", exactly like the Part A reward.
* Decoding is **greedy** with `max_new_tokens=256`, the setting used for the reported before/after metrics.

## Technologies

Python · FastAPI + Uvicorn · PyTorch + 🤗 Transformers (inference) · pydantic (validation) · vanilla HTML/CSS/JS (no build step) · pytest.

## Project structure

```
.
├── app/
│   ├── main.py            # FastAPI app factory: lifespan (loads the model once), routes, error handlers
│   ├── inference.py       # CodeGenerator: model loading, device/dtype choice, generation
│   ├── prompting.py       # training-format prompt + answer parsing (mirrors the Part A notebook)
│   ├── sandbox.py         # sandboxed test runner (copied from the Part A frozen reward cell)
│   ├── schemas.py         # request/response models and input validation
│   ├── config.py          # environment-based settings and input limits
│   ├── errors.py
│   └── static/            # index.html, styles.css, app.js
├── scripts/
│   ├── download_model.py  # fetch the trained model from the Hugging Face Hub
│   └── smoke_test.py      # real-inference check with YOUR checkpoint
├── tests/                 # pytest suite (see "Testing")
├── docs/DEMO_SCRIPT.md    # 1-minute demo script and recording procedure
├── models/                # put the trained model here (git-ignored)
├── requirements.txt · requirements-dev.txt · .env.example · pytest.ini
└── README.md
```

## Prerequisites

* Python **3.10+** (developed on 3.12), `git`.
* About **3 GB** of free RAM for the 0.5B model on CPU (fp32). A CUDA GPU is optional and used automatically when present.
* The trained model from Part A (merged weights, pushed to the Hugging Face Hub by the notebook).
* "Run my asserts" needs Linux, macOS or WSL (it uses POSIX resource limits). On native Windows the app works without that option (it hides automatically).

## Installation

```bash
git clone https://github.com/BoungabMohamed/MBPP-Code-Generator
cd MBPP-Code-Generator

python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

pip install -r requirements.txt
# CPU-only machine and want a smaller PyTorch download?
#   pip install torch --index-url https://download.pytorch.org/whl/cpu   (then the line above)
```

## Get the trained model

The Part A notebook pushes the merged model to `https://huggingface.co/bounegab/qwen2.5-coder-0.5b-grpo-mbpp`.
Choose **one** option:

**A. Download it into `models/grpo-mbpp` (recommended)**

```bash
python scripts/download_model.py bounegab/qwen2.5-coder-0.5b-grpo-mbpp
```

**B. Copy it from the notebook's output folder**: place the contents of `.../final/merged/`
(`config.json`, `model.safetensors`, tokenizer files, …) in `models/grpo-mbpp/`.

**C. Let the app fetch it on first start**: `export MODEL_REPO_ID=<username>/qwen2.5-coder-0.5b-grpo-mbpp`
(cached in `~/.cache/huggingface`). For a private repo run `hf auth login` first; never put the token in this repo.

Verify the real model with the smoke test (loads your checkpoint, answers 4 small tasks, runs the tests):

```bash
python scripts/smoke_test.py
```

## Configuration

Copy `.env.example` to `.env` if you want to change anything (all variables are optional):

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_DIR` | `models/grpo-mbpp` | folder with the trained model (relative paths start at the project root) |
| `MODEL_REPO_ID` | _empty_ | Hub repo id used when `MODEL_DIR` does not exist |
| `DEVICE` | `auto` | `auto`, `cpu` or `cuda` |
| `MAX_NEW_TOKENS` | `256` | token budget per answer (16-512) |
| `ENABLE_CODE_EXECUTION` | `true` | allow "run my asserts"; set `false` if untrusted people can reach the app |

## Run

```bash
uvicorn app.main:app --port 8000            # add --env-file .env if you created one
```

Open **http://127.0.0.1:8000**. Startup logs `Model ready in …s` when the model is loaded. API docs: `/api/docs`.

On a remote GPU machine (e.g. Vast.ai) use `--host 0.0.0.0` and an SSH tunnel (`ssh -L 8000:localhost:8000 user@host`)
instead of exposing the port publicly.

## Usage

1. Type a task description (10-1000 characters), e.g. *Write a function to find the largest number in a list.*
2. Optionally add one `assert` per line, e.g. `assert largest_number([3, 9, 2]) == 9`.
   The model was trained with one example test in its prompt (it tells the model the function name), so including one gives the best results.
3. Tick **Run my asserts** to execute all your asserts against the generated code.
4. Click **Generate code**. On CPU an answer can take from several seconds to about a minute.
5. Copy the code, inspect the raw model output, or click **Try another input**.

### API

`POST /api/generate`

```json
{ "description": "Write a function to find the largest number in a list.",
  "example_tests": ["assert largest_number([3, 9, 2]) == 9"],
  "run_tests": true }
```

returns `code`, `found_code_block`, `raw_output`, `generation {new_tokens, truncated, seconds, device, model}` and,
when requested, `tests {passed, total, status, detail}`. Errors always look like
`{"error": {"code": "...", "message": "..."}}` (422 invalid input, 503 model not loaded, 500 generation failed).
`GET /api/health` reports the model state and the input limits.

## Testing

```bash
pip install -r requirements-dev.txt
pytest
```

| Test file | What it covers |
|---|---|
| `test_prompting.py` | the prompt equals the training prompt character for character; answer parsing |
| `test_sandbox.py` | correct / partial / wrong / syntax error / infinite loop / crash / forged output / env scrubbing |
| `test_api.py` | request validation (12 invalid payloads), response structure, error mapping, no data leaks in errors, code-execution switch, static files, model released on shutdown |
| `test_inference.py` | the **real** `CodeGenerator` + transformers code path on a tiny randomly-initialised model: loading, greedy determinism, token budget, graceful failure for missing/corrupt checkpoints, model loaded exactly once, degraded start |

`test_api.py` replaces the model with a test double and `test_inference.py` uses random weights: they verify the
**plumbing**, not the quality of your model. To verify the real checkpoint run `python scripts/smoke_test.py`
(and try the app in the browser).

## Demo

[![Watch the Demo](assets/demo-thumbnail.png)](https://www.youtube.com/watch?v=yuXtrbeyTTg)

Click the preview to watch the full demonstration.

