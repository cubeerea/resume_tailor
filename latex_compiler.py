"""LaTeX integration: renders Jinja2 template and compiles to PDF."""

import os
import subprocess
from pathlib import Path

from jinja2 import Environment, FileSystemLoader

TEMPLATE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates")
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


def _latex_escape(text: str) -> str:
    """Escape special LaTeX characters in user-supplied text."""
    replacements = {
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    for char, escaped in replacements.items():
        text = text.replace(char, escaped)
    return text


_URL_KEYS = {"email", "linkedin", "website", "github", "link"}


def _escape_data(data, _key=None):
    """Recursively escape all string values in the resume data dict.

    URL fields (email, linkedin, website, github, link) are left unescaped
    so they work inside \\href{}.
    """
    if isinstance(data, str):
        if _key in _URL_KEYS:
            return data
        return _latex_escape(data)
    if isinstance(data, list):
        return [_escape_data(item, _key) for item in data]
    if isinstance(data, dict):
        return {k: _escape_data(v, k) for k, v in data.items()}
    return data


def _prepare_template_data(resume_data: dict) -> dict:
    """Escape data and add raw URL / display variants for the template."""
    # Keep raw URLs before escaping
    raw_urls = {
        "email_raw": resume_data.get("email", ""),
        "linkedin_raw": resume_data.get("linkedin", ""),
        "website_raw": resume_data.get("website", ""),
        "github_raw": resume_data.get("github", ""),
    }

    # Compute display versions (strip protocol, trailing slash)
    def _display(url):
        d = url.replace("https://", "").replace("http://", "").rstrip("/")
        return _latex_escape(d)

    raw_urls["linkedin_display"] = _display(resume_data.get("linkedin", ""))
    raw_urls["website_display"] = _display(resume_data.get("website", ""))

    safe_data = _escape_data(resume_data)

    safe_data.update(raw_urls)
    return safe_data


def render_tex(resume_data: dict) -> str:
    """Render the LaTeX template with Jinja2, using LaTeX-friendly delimiters."""
    env = Environment(
        loader=FileSystemLoader(TEMPLATE_DIR),
        # Use delimiters that don't clash with LaTeX braces
        block_start_string=r"\BLOCK{",
        block_end_string="}",
        variable_start_string=r"\VAR{",
        variable_end_string="}",
        comment_start_string=r"\#{",
        comment_end_string="}",
        autoescape=False,
    )
    template = env.get_template("resume.tex")
    safe_data = _prepare_template_data(resume_data)
    return template.render(**safe_data)


def compile_pdf(resume_data: dict) -> tuple[Path | None, str]:
    """Render template → write .tex → run pdflatex → return (pdf_path, log).

    Returns (None, error_log) on failure.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    tex_content = render_tex(resume_data)

    tex_path = os.path.join(OUTPUT_DIR, "tailored_resume.tex")
    with open(tex_path, "w") as f:
        f.write(tex_content)

    # Run pdflatex twice for references/layout stability
    for _ in range(2):
        result = subprocess.run(
            ["pdflatex", "-interaction=nonstopmode", "-output-directory", OUTPUT_DIR, tex_path],
            capture_output=True,
            text=True,
            timeout=30,
        )

    pdf_path = Path(OUTPUT_DIR) / "tailored_resume.pdf"

    # Read the log regardless of outcome
    log_path = Path(OUTPUT_DIR) / "tailored_resume.log"
    log_text = log_path.read_text() if log_path.exists() else result.stderr

    # Cleanup auxiliary files
    for ext in (".aux", ".log", ".out"):
        aux = Path(OUTPUT_DIR) / f"tailored_resume{ext}"
        if aux.exists():
            aux.unlink()

    if pdf_path.exists():
        return pdf_path, log_text
    return None, log_text
