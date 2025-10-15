# gradio-demo

A minimal Gradio demo app that predicts ICU intervention risk in 6 hours and optionally explains rationale with an LLM.

## Requirements

- Python 3.9+
- See `requirements.txt`

## Quick start

1. (Optional) Create and activate a virtual environment
2. Install dependencies
3. Run the app

```bash
# 1) optional venv
python -m venv .venv
source .venv/bin/activate

# 2) install deps
pip install -r requirements.txt

# 3) run
python app.py
```

If you want LLM explanations, set `OPENAI_API_KEY` and optionally `OPENAI_MODEL`.

```bash
export OPENAI_API_KEY=sk-...  # macOS/zsh
# export OPENAI_MODEL=gpt-4o-mini
```

## GitHub

This repo includes a `.gitignore` suitable for Python/macOS projects.