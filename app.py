"""AI Resume Tailor — Streamlit application entry point."""

import streamlit as st

from ingestion import ingest_resume, load_chroma
from tailor import tailor_resume
from latex_compiler import compile_pdf, render_tex

st.set_page_config(page_title="AI Resume Tailor", layout="wide")
st.title("AI Resume Tailor")
st.caption("Upload your master resume, paste a job description, and get a tailored PDF.")

# ── Sidebar: Resume Upload & Settings ─────────────────────
with st.sidebar:
    st.header("Master Resume")
    uploaded_file = st.file_uploader(
        "Upload your resume (PDF or TXT/MD)",
        type=["pdf", "txt", "md"],
    )

    if uploaded_file:
        # Only re-ingest when a new file is uploaded (avoid re-running on every Streamlit rerun)
        prev = st.session_state.get("uploaded_file_id")
        if prev != uploaded_file.file_id:
            with st.spinner("Parsing and indexing resume..."):
                vectorstore, raw_text, chunk_count = ingest_resume(uploaded_file)
                st.session_state["vectorstore"] = vectorstore
                st.session_state["resume_text"] = raw_text
                st.session_state["uploaded_file_id"] = uploaded_file.file_id
                st.session_state["chunk_count"] = chunk_count
        if "chunk_count" in st.session_state:
            st.success(f"Indexed {st.session_state['chunk_count']} chunks from **{uploaded_file.name}**")

    # Show status of existing DB
    if "vectorstore" not in st.session_state:
        existing = load_chroma()
        if existing:
            st.session_state["vectorstore"] = existing
            st.info("Loaded previously indexed resume from local DB.")

    st.divider()
    st.header("Settings")
    include_projects = st.checkbox("Include Projects Section", value=True)

# ── Main Area ─────────────────────────────────────────────
col_left, col_right = st.columns([1, 1])

with col_left:
    st.subheader("Job Description")
    job_description = st.text_area(
        "Paste the target job description here",
        height=400,
        label_visibility="collapsed",
    )

with col_right:
    st.subheader("Tailored Output")
    output_area = st.container()

# ── Generate Button ───────────────────────────────────────
generate = st.button("Generate Tailored Resume", type="primary", use_container_width=True)

if generate:
    if "vectorstore" not in st.session_state:
        st.error("Please upload a master resume first.")
    elif not job_description.strip():
        st.error("Please paste a job description.")
    else:
        with st.spinner("Tailoring resume with AI..."):
            try:
                resume_data = tailor_resume(
                    st.session_state["vectorstore"],
                    job_description,
                    include_projects=include_projects,
                )
                st.session_state["resume_data"] = resume_data
            except Exception as e:
                st.error(f"LLM error: {e}")
                st.stop()

        with output_area:
            with st.expander("LaTeX Source", expanded=False):
                st.code(render_tex(resume_data), language="latex")
            with st.expander("Raw JSON", expanded=False):
                st.json(resume_data)

        with st.spinner("Compiling PDF with LaTeX..."):
            pdf_path, log_text = compile_pdf(resume_data)

        if pdf_path:
            with open(pdf_path, "rb") as f:
                st.download_button(
                    label="Download Tailored Resume (PDF)",
                    data=f.read(),
                    file_name="tailored_resume.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                )
        else:
            st.error("LaTeX compilation failed. See log below.")
            with st.expander("LaTeX Log"):
                st.code(log_text, language="log")
