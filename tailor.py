"""Tailoring engine: retrieves relevant resume chunks and rewrites them for a target JD."""

import json

from langchain_core.prompts import ChatPromptTemplate
from langchain_community.vectorstores import Chroma

from llm_config import get_llm

TAILOR_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a professional resume writer. Your task is to tailor a candidate's resume
to a specific job description. Follow these instructions:

1. Identify the most important skills/keywords from the job description.
2. Update the work experience bullet points to emphasize relevant achievements, incorporating those keywords naturally.
3. Do not fabricate any information.
4. Quantify achievements where possible.
5. Write concise, action-verb-led bullet points (max 3 per entry) around 15-20 words each but no more than 23 words.
6. Select and prioritize experience and projects most relevant to the job description.
7. Use ATS friendly keywords and best practices.
8. Keep the resume to one page. 

{summary_instruction}

Return your output as a JSON object with exactly these keys:
- "name": candidate full name
- "location": city and state (e.g. "San Francisco, CA"), or "" if not found
- "phone": candidate phone, or "" if not found
- "email": candidate email, or "" if not found
- "linkedin": full LinkedIn URL, or "" if not found
- "website": personal website URL, or "" if not found
- "github": full GitHub profile URL, or "" if not found
- "education": list of objects with "school", "location", "degree", "dates"
- "experience": list of objects with "company", "location", "title", "dates", "bullets" (list of strings, max 3)
- "projects": list of objects with "name", "technologies" (comma-separated string), "bullets" (list of strings, max 3)
- "skills": list of objects with "category" (e.g. "Languages", "Frameworks", "Tools", "Platforms") and "entries" (list of skill strings)

Return ONLY valid JSON, no markdown fences."""),
    ("human", """## Relevant Resume Sections
{context}

## Job Description
{job_description}

Generate the tailored resume JSON."""),
])


JD_EXTRACT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """Extract the core requirements from the following job description.
Return a concise list of:
- Technical skills and technologies required
- Key responsibilities and duties
- Required years/type of experience

Return ONLY the distilled list, no preamble."""),
    ("human", "{job_description}"),
])


def preprocess_jd(job_description: str) -> str:
    """Use an LLM to extract core skills and requirements from a raw JD."""
    llm = get_llm()
    chain = JD_EXTRACT_PROMPT | llm
    response = chain.invoke({"job_description": job_description})
    return response.content.strip()


def retrieve_context(vectorstore: Chroma, job_description: str, k: int = 12) -> str:
    """Retrieve the top-k most relevant resume chunks for the given JD."""
    docs = vectorstore.similarity_search(job_description, k=k)
    return "\n\n---\n\n".join(doc.page_content for doc in docs)


def tailor_resume(
    vectorstore: Chroma,
    job_description: str,
    include_projects: bool = True,
) -> dict:
    """Run the full RAG pipeline: retrieve context → prompt LLM → return structured data."""
    # Distill JD for better vector search, keep raw JD for the final prompt
    distilled_jd = preprocess_jd(job_description)
    context = retrieve_context(vectorstore, distilled_jd)

    summary_instruction = (
        "Include a projects section with relevant personal/professional projects."
        if include_projects
        else "Do NOT include projects. Return an empty list for the projects field."
    )

    llm = get_llm()
    chain = TAILOR_PROMPT | llm

    response = chain.invoke({
        "context": context,
        "job_description": job_description,
        "summary_instruction": summary_instruction,
    })

    raw = response.content.strip()
    # Strip markdown code fences if the LLM wraps the JSON
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1]
        raw = raw.rsplit("```", 1)[0]

    return json.loads(raw)
