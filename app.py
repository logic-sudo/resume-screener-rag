import html
import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from rag_core import ResumeRAGPipeline

load_dotenv()

RESUMES_DIR = Path("data/resumes")
RESUMES_DIR.mkdir(parents=True, exist_ok=True)


def highlight_keywords(text: str, keywords: list[str]) -> str:
    escaped_text = html.escape(text)
    escaped_keywords = {
        html.escape(keyword.strip())
        for keyword in keywords
        if isinstance(keyword, str) and keyword.strip()
    }
    if not escaped_keywords:
        return escaped_text

    pattern = re.compile(
        "|".join(re.escape(keyword) for keyword in sorted(escaped_keywords, key=len, reverse=True)),
        re.IGNORECASE,
    )
    return pattern.sub(lambda match: f"<mark>{match.group(0)}</mark>", escaped_text)


def clear_screening_results() -> None:
    for key in (
        "screening_assessment",
        "screening_docs",
        "screening_query",
        "selected_candidate_name",
        "selected_candidate_files",
    ):
        st.session_state.pop(key, None)


st.set_page_config(page_title="Resume Screening RAG Assistant", layout="wide")
st.title("Resume-to-Job Matching & Screening Assistant")
st.caption("Hybrid Retrieval (Custom Tech BM25 + FAISS Semantic Search) + Groq LLM Synthesis")

# Sidebar Configuration
with st.sidebar:
    st.header("1. Resume Knowledge Base")
    with st.form("resume_upload_form", clear_on_submit=True):
        uploaded_files = st.file_uploader(
            "Upload Resumes (.pdf or .txt)",
            type=["pdf", "txt"],
            accept_multiple_files=True,
        )
        upload_submitted = st.form_submit_button("Add resumes")
    if upload_submitted and uploaded_files:
        for uf in uploaded_files:
            dest = RESUMES_DIR / Path(uf.name).name
            dest.write_bytes(uf.getvalue())
        st.success(f"Saved {len(uploaded_files)} resume(s).")
        st.cache_resource.clear()
        clear_screening_results()

    existing_files = sorted(
        f.name
        for f in RESUMES_DIR.iterdir()
        if f.is_file() and f.suffix.lower() in {".pdf", ".txt"}
    )
    st.write(f"**Indexed Resumes ({len(existing_files)}):**")
    for fname in existing_files:
        st.text(f"• {fname}")

    if "removed_resume_count" in st.session_state:
        st.success(f"Removed {st.session_state.pop('removed_resume_count')} resume(s).")
    if existing_files:
        with st.form("remove_resume_form"):
            files_to_remove = st.multiselect(
                "Select resume files to remove",
                options=existing_files,
            )
            confirm_removal = st.checkbox(
                "I understand selected files will be permanently deleted."
            )
            remove_submitted = st.form_submit_button("Remove selected resumes")
        st.caption(
            "Uploaded and generated resumes share this folder; any selected file will be deleted."
        )
        if remove_submitted:
            if not files_to_remove:
                st.warning("Select at least one resume to remove.")
                st.stop()
            if not confirm_removal:
                st.warning("Confirm permanent deletion before removing resumes.")
                st.stop()
            for filename in files_to_remove:
                file_path = RESUMES_DIR / filename
                if file_path.parent != RESUMES_DIR or file_path.suffix.lower() not in {".pdf", ".txt"}:
                    st.error(f"Cannot remove invalid resume path: {filename}")
                    st.stop()
                file_path.unlink()
            st.session_state["removed_resume_count"] = len(files_to_remove)
            st.cache_resource.clear()
            clear_screening_results()
            st.rerun()

    st.divider()
    st.header("2. Retrieval Settings")
    retrieval_mode = st.radio(
        "Retrieval Strategy",
        options=["hybrid", "basic"],
        format_func=lambda x: "Hybrid (BM25 + FAISS)" if x == "hybrid" else "Basic (FAISS Only)",
    )
    bm25_weight = st.slider("BM25 Keyword Weight", 0.0, 1.0, 0.45, 0.05, disabled=(retrieval_mode == "basic"))
    top_k = st.slider("Top-K Chunks Retrieved", 2, 10, 5)
    groq_model = st.selectbox("Groq LLM Model", ["openai/gpt-oss-20b", "openai/gpt-oss-120b"])


@st.cache_resource
def get_pipeline(bm25_w: float, k: int, model: str):
    pipeline = ResumeRAGPipeline(
        groq_model=model,
        bm25_weight=bm25_w,
        semantic_weight=round(1.0 - bm25_w, 2),
        top_k=k,
    )
    chunk_count = pipeline.ingest_directory(RESUMES_DIR)
    return pipeline, chunk_count


if not existing_files:
    st.warning("No resumes found in `data/resumes`. Run `python generate_data.py` or upload resumes in the sidebar.")
    st.stop()

if not os.getenv("GROQ_API_KEY"):
    st.error("Missing `GROQ_API_KEY`. Add it to your `.env` file before running queries.")
    st.stop()

pipeline, chunk_count = get_pipeline(bm25_weight, top_k, groq_model)

# Main Screening Interface
sample_prompts = [
    "Find candidates with 3+ years of hands-on Python and AWS experience who have built production ETL pipelines.",
    "Find engineers with 3+ years of C++ experience who have built low-latency distributed systems; cite performance evidence.",
    "Find candidates who have built production RAG applications using LangChain and vector databases; cite deployment evidence.",
    "Find candidates with hands-on Snowflake experience in analytics or data engineering, and distinguish project experience from skills-only mentions.",
]

selected_sample = st.selectbox("Sample Recruiter Questions (or type your own below):", [""] + sample_prompts)
st.caption(
    "For a focused shortlist, include the role or domain, required technologies, minimum experience, "
    "and the kind of project or production evidence you want to see."
)
query = st.text_area(
    "Describe the role requirements or ask a specific screening question:",
    value=selected_sample,
    height=100,
    placeholder="e.g., Find candidates with 3+ years of Python and AWS experience who have built ETL pipelines...",
)

if st.button("Screen Candidates", type="primary") and query.strip():
    with st.spinner("Retrieving matching resume sections and evaluating candidates..."):
        assessment, retrieved_docs = pipeline.screen_candidates(query.strip(), mode=retrieval_mode)
    st.session_state["screening_assessment"] = assessment
    st.session_state["screening_docs"] = retrieved_docs
    st.session_state["screening_query"] = query.strip()
    st.session_state.pop("selected_candidate_name", None)
    st.session_state.pop("selected_candidate_files", None)

if "screening_assessment" in st.session_state:
    assessment = st.session_state["screening_assessment"]
    retrieved_docs = st.session_state["screening_docs"]
    col1, col2 = st.columns([3, 2])
    with col1:
        st.caption(f"Results for: {st.session_state['screening_query']}")
        st.subheader("Screening Assessment")
        st.markdown(assessment["assessment"])
        st.info(
            "Match groups are based only on the retrieved top-K resume excerpts. "
            "Candidates listed as not assessed were not evaluated for this query."
        )

        ranking = assessment["ranking"]
        if ranking:
            match_labels = {
                "strong": "Strong matches",
                "possible": "Possible matches",
                "no_match": "No match in retrieved evidence",
            }
            table_rows = []
            for candidate in ranking:
                if candidate.get("match_level") not in match_labels:
                    candidate["match_level"] = "possible"
                evidence_sources = [
                    f"{source.get('source_file', '')} [{source.get('section', '')}]"
                    for source in candidate["evidence_sources"]
                    if isinstance(source, dict)
                ]
                table_rows.append(
                    {
                        "Rank": candidate["rank"],
                        "Candidate": candidate["candidate_name"],
                        "Match Group": match_labels[candidate["match_level"]],
                        "Score": candidate["score"],
                        "Matched Skills": ", ".join(candidate["matched_skills"]) or "Not identified",
                        "Missing Requirements": ", ".join(candidate["missing_requirements"]) or "None identified",
                        "Evidence": ", ".join(dict.fromkeys(evidence_sources)) or "Not provided",
                    }
                )
            ranking_df = pd.DataFrame(table_rows)
            st.download_button(
                "Download ranking as CSV",
                data=ranking_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="candidate-ranking.csv",
                mime="text/csv",
            )

            match_groups = [
                ("strong", "Strong matches"),
                ("possible", "Possible matches"),
                ("no_match", "No match in retrieved evidence"),
            ]
            for match_level, label in match_groups:
                group = [
                    candidate
                    for candidate in ranking
                    if candidate["match_level"] == match_level
                ]
                st.subheader(label)
                if not group:
                    st.caption("None identified in the retrieved excerpts.")
                    continue

                st.dataframe(
                    ranking_df.loc[
                        ranking_df["Match Group"] == label
                    ].drop(columns=["Match Group"]),
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "Rank": st.column_config.NumberColumn(width="small"),
                        "Score": st.column_config.ProgressColumn(
                            min_value=0,
                            max_value=100,
                            format="%d%%",
                            width="small",
                        ),
                    },
                )
                for candidate in group:
                    button_col, summary_col = st.columns([1, 3])
                    with button_col:
                        if st.button(
                            candidate["candidate_name"],
                            key=f"view_candidate_{candidate['rank']}",
                            help="View this candidate's retrieved resume sections",
                        ):
                            st.session_state["selected_candidate_name"] = candidate["candidate_name"]
                            st.session_state["selected_candidate_files"] = sorted(
                                {
                                    doc.metadata["source_file"]
                                    for doc in retrieved_docs
                                    if doc.metadata["candidate_name"] == candidate["candidate_name"]
                                }
                            )
                    with summary_col:
                        with st.expander(
                            f"#{candidate['rank']} • {candidate['candidate_name']} — {candidate['score']}% summary"
                        ):
                            st.write(candidate["summary"] or "No summary provided.")

        else:
            st.info("No candidate excerpts were retrieved, so no candidates could be assessed.")

        not_assessed = assessment.get("not_assessed", [])
        if not_assessed:
            with st.expander(f"Not assessed ({len(not_assessed)} candidates)"):
                st.caption(
                    "These resumes did not appear in the retrieved top-K excerpts. "
                    "They are not classified as no-match."
                )
                st.write(
                    ", ".join(
                        f"{candidate['candidate_name']} ({candidate['source_file']})"
                        for candidate in not_assessed
                    )
                )

    with col2:
        selected_name = st.session_state.get("selected_candidate_name")
        selected_files = set(st.session_state.get("selected_candidate_files", []))
        if selected_name:
            st.subheader(f"Resume sections: {selected_name}")
            sections = {}
            for doc in retrieved_docs:
                meta = doc.metadata
                if (
                    meta["candidate_name"] == selected_name
                    and (not selected_files or meta["source_file"] in selected_files)
                ):
                    sections.setdefault((meta["source_file"], meta["section"]), doc)

            if sections:
                st.caption("Full retrieved sections are shown once; matched skills are highlighted.")
                selected_candidate = next(
                    (
                        candidate
                        for candidate in assessment["ranking"]
                        if candidate["candidate_name"] == selected_name
                    ),
                    {},
                )
                for (source_file, section), doc in sections.items():
                    with st.expander(f"{section} — {source_file}", expanded=True):
                        st.markdown(
                            "<pre style='white-space: pre-wrap;'>"
                            + highlight_keywords(
                                doc.page_content,
                                selected_candidate.get("matched_skills", []),
                            )
                            + "</pre>",
                            unsafe_allow_html=True,
                        )
            else:
                st.info("No retrieved resume sections are available for this candidate.")
        else:
            st.subheader(f"Retrieved Evidence ({len(retrieved_docs)} chunks)")
            sections = {}
            for doc in retrieved_docs:
                meta = doc.metadata
                sections.setdefault((meta["source_file"], meta["section"]), doc)
            for idx, ((source_file, section), doc) in enumerate(sections.items(), 1):
                meta = doc.metadata
                with st.expander(f"#{idx} • {meta['candidate_name']} [{section}]"):
                    st.caption(f"Source: `{source_file}`")
                    st.text(doc.page_content)