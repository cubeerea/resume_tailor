# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Is

AI Resume Tailor — a local-first Streamlit app that takes a master resume + job description and produces a tailored, ATS-friendly PDF. Uses RAG (LangChain + ChromaDB) to select relevant experience, an LLM to rewrite it, and LaTeX to compile the final PDF.

## Commands

```bash
# Install dependencies (use a venv)
pip install -r requirements.txt

# Run the app
streamlit run app.py

# LaTeX must be available on PATH
pdflatex --version
```

No test suite exists yet. No linter is configured.

## Architecture

The app has four modules, each handling one pipeline stage:

1. **`ingestion.py`** — Parses uploaded PDF/text resumes, chunks them with `RecursiveCharacterTextSplitter`, and stores embeddings in a local ChromaDB collection (`db/` directory) using `all-MiniLM-L6-v2`.

2. **`tailor.py`** — RAG engine. Retrieves the top-k chunks most relevant to the pasted job description, then prompts the LLM to produce a structured JSON object (`name`, `summary`, `skills`, `experience`, `education`).

3. **`latex_compiler.py`** — Takes the JSON dict, escapes LaTeX special characters, renders `templates/resume.tex` via Jinja2 (using `\VAR{}` / `\BLOCK{}` delimiters to avoid clashing with LaTeX braces), and shells out to `pdflatex`.

4. **`app.py`** — Streamlit UI. Sidebar for upload + settings, two-column layout (JD input | JSON preview), generate button, PDF download.

**`llm_config.py`** — Single-point LLM configuration. Reads `.env` to choose between OpenRouter (cloud) and Ollama (local). Change `LLM_PROVIDER` and `LLM_MODEL` there to swap models.

## Key Conventions

- LLM output schema is enforced in `tailor.py`'s system prompt — if you change the JSON keys, update both the prompt and `templates/resume.tex`.
- The Jinja2/LaTeX template uses non-standard delimiters: `\BLOCK{}`, `\VAR{}`, `\#{}`. Standard `{{ }}` will break.
- `db/` contains ChromaDB data with potentially sensitive resume content — it's gitignored.
- LaTeX aux files are cleaned up after compilation in `latex_compiler.py`.
