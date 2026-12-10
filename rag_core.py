import os
import re
import json
from pathlib import Path
from typing import List, Dict, Tuple, Any

import dotenv
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_groq import ChatGroq

dotenv.load_dotenv()

# Regex matching common resume section headings
SECTION_HEADER_PATTERN = re.compile(
    r"^(SUMMARY|PROFILE|OBJECTIVE|TECHNICAL SKILLS|SKILLS|SKILLS & STACK|CORE COMPETENCIES|"
    r"TECHNICAL PROFICIENCIES|WORK EXPERIENCE|EXPERIENCE|PROFESSIONAL HISTORY|WORK HISTORY|"
    r"PROJECTS|PROJECTS & EXPERIENCE|EDUCATION|ACADEMIC BACKGROUND|CERTIFICATIONS)\b.*$",
    re.IGNORECASE | re.MULTILINE,
)


def tech_aware_tokenizer(text: str) -> List[str]:
    """
    Preserves technical tokens like C++, C#, Node.js, CI/CD, PostgreSQL/PostGIS
    while normalizing case and stripping trailing punctuation.
    """
    tokens = re.findall(r"[a-zA-Z0-9+#./-]+", text.lower())
    cleaned = [t.strip(".-/") for t in tokens if len(t.strip(".-/")) > 0]
    return cleaned


def load_resume_text(file_path: Path) -> str:
    if file_path.suffix.lower() == ".pdf":
        reader = PdfReader(str(file_path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return file_path.read_text(encoding="utf-8", errors="ignore")


def extract_candidate_name(text: str, fallback_filename: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        # First line is typically the candidate's name (strip role suffixes after | or —)
        first_line = re.split(r"[|—–-]", lines[0])[0].strip()
        if 2 <= len(first_line.split()) <= 4:
            return first_line.title()
    return fallback_filename


def chunk_resume_by_section(text: str, source_file: str) -> List[Document]:
    """
    Splits a single resume into semantic sections while attaching candidate metadata
    to every chunk so candidate identity is never lost during retrieval.
    """
    candidate_name = extract_candidate_name(text, source_file)
    matches = list(SECTION_HEADER_PATTERN.finditer(text))

    chunks: List[Document] = []
    if not matches:
        # Fallback: whole resume as one chunk if no standard headers are detected
        chunks.append(
            Document(
                page_content=f"Candidate: {candidate_name}\n{text.strip()}",
                metadata={
                    "candidate_name": candidate_name,
                    "source_file": source_file,
                    "section": "FULL_RESUME",
                },
            )
        )
        return chunks

    # Header / intro block before first section
    intro = text[: matches[0].start()].strip()
    if intro:
        chunks.append(
            Document(
                page_content=f"Candidate: {candidate_name}\nSection: HEADER\n{intro}",
                metadata={
                    "candidate_name": candidate_name,
                    "source_file": source_file,
                    "section": "HEADER",
                },
            )
        )

    for idx, match in enumerate(matches):
        section_title = match.group(0).strip().upper()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
        body = text[start:end].strip()
        if body:
            chunks.append(
                Document(
                    page_content=f"Candidate: {candidate_name}\nSection: {section_title}\n{body}",
                    metadata={
                        "candidate_name": candidate_name,
                        "source_file": source_file,
                        "section": section_title,
                    },
                )
            )
    return chunks


class ResumeRAGPipeline:
    def __init__(
        self,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        groq_model: str = "openai/gpt-oss-20b",
        bm25_weight: float = 0.45,
        semantic_weight: float = 0.55,
        top_k: int = 5,
    ):
        self.embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
        self.groq_model = groq_model
        self.bm25_weight = bm25_weight
        self.semantic_weight = semantic_weight
        self.top_k = top_k

        self.documents: List[Document] = []
        self.vectorstore = None
        self.basic_retriever = None
        self.hybrid_retriever = None

    def ingest_directory(self, resumes_dir: Path) -> int:
        all_chunks: List[Document] = []
        for file_path in sorted(resumes_dir.iterdir()):
            if file_path.suffix.lower() in {".txt", ".pdf"}:
                raw_text = load_resume_text(file_path)
                chunks = chunk_resume_by_section(raw_text, file_path.name)
                all_chunks.extend(chunks)

        if not all_chunks:
            raise ValueError(f"No .txt or .pdf resumes found in {resumes_dir}")

        self.documents = all_chunks

        # 1. Dense Vector Retriever (FAISS)
        self.vectorstore = FAISS.from_documents(self.documents, self.embeddings)
        self.basic_retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": self.top_k}
        )

        # 2. Sparse Keyword Retriever (Custom BM25)
        bm25_retriever = BM25Retriever.from_documents(
            self.documents,
            preprocess_func=tech_aware_tokenizer,
        )
        bm25_retriever.k = self.top_k

        # 3. Hybrid Ensemble Retriever (Reciprocal Rank Fusion)
        self.hybrid_retriever = EnsembleRetriever(
            retrievers=[bm25_retriever, self.basic_retriever],
            weights=[self.bm25_weight, self.semantic_weight],
        )
        return len(all_chunks)

    def retrieve(self, query: str, mode: str = "hybrid") -> List[Document]:
        if mode == "basic":
            return self.basic_retriever.invoke(query)[: self.top_k]
        return self.hybrid_retriever.invoke(query)[: self.top_k]

    def screen_candidates(
        self, query: str, mode: str = "hybrid"
    ) -> Tuple[Dict[str, Any], List[Document]]:
        retrieved_docs = self.retrieve(query, mode=mode)

        context_blocks = []
        for i, doc in enumerate(retrieved_docs, 1):
            meta = doc.metadata
            context_blocks.append(
                f"[Evidence {i} | File: {meta['source_file']} | Candidate: {meta['candidate_name']} | Section: {meta['section']}]\n"
                f"{doc.page_content}"
            )
        context_str = "\n\n---\n\n".join(context_blocks)

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You are an objective technical recruiter screening candidates strictly based on the provided resume excerpts.\n"
                    "RULES:\n"
                    "1. Base every claim ONLY on the provided resume excerpts. Do not assume or extrapolate unstated skills.\n"
                    "2. Rank matching candidates clearly and cite the exact resume section and file name for every qualification.\n"
                    "3. Ignore demographic proxies (age, graduation year, gender, or institutional prestige) unless explicitly asked.\n"
                    "4. You are only evaluating the retrieved top-K excerpts. Do not claim that no other candidates "
                    "exist or that the full resume collection was evaluated.\n"
                    "5. Return only valid JSON with this exact top-level shape:\n"
                    '{{"assessment":"short assessment of retrieved excerpts only","ranking":[{{"rank":1,"candidate_name":"name","score":85,'
                    '"match_level":"strong|possible|no_match",'
                    '"matched_skills":["skill"],"missing_requirements":["requirement"],'
                    '"evidence_sources":[{{"source_file":"file.txt","section":"SKILLS"}}],"summary":"brief evidence-based summary"}}]}}\n'
                    "6. Score 0-100 based only on how strongly the resume evidence matches the recruiter question.\n"
                    "7. Include one ranking entry for each candidate represented in the retrieved excerpts.\n"
                    "8. Missing requirements must be requirements unsupported by that candidate's excerpts.\n"
                    "9. match_level must be exactly one of strong, possible, or no_match. Use strong when excerpts "
                    "explicitly support most core requirements; possible when there is "
                    "some relevant evidence but key requirements are unclear or unsupported; use no_match only "
                    "when excerpts explicitly contradict a core requirement. Missing mentions alone are not proof "
                    "that a candidate lacks a skill; classify those as possible.\n"
                    "10. The assessment must say that candidates outside the retrieved excerpts were not assessed.",
                ),
                (
                    "human",
                    "Recruiter Question:\n{question}\n\nRetrieved Resume Excerpts:\n{context}",
                ),
            ]
        )

        llm = ChatGroq(
            model=self.groq_model,
            temperature=0.0,
            api_key=os.getenv("GROQ_API_KEY"),
        )
        chain = prompt | llm | StrOutputParser()
        raw_answer = chain.invoke({"question": query, "context": context_str})

        try:
            clean_answer = raw_answer.strip()
            if clean_answer.startswith("```"):
                clean_answer = re.sub(r"^```(?:json)?\s*", "", clean_answer)
                clean_answer = re.sub(r"\s*```$", "", clean_answer)
            result = json.loads(clean_answer)
        except (json.JSONDecodeError, TypeError):
            candidate_sources: Dict[str, List[Dict[str, str]]] = {}
            for doc in retrieved_docs:
                meta = doc.metadata
                candidate_sources.setdefault(meta["candidate_name"], []).append(
                    {
                        "source_file": meta["source_file"],
                        "section": meta["section"],
                    }
                )

            ranking = []
            for index, (candidate_name, evidence_sources) in enumerate(
                candidate_sources.items(), start=1
            ):
                ranking.append(
                    {
                        "rank": index,
                        "candidate_name": candidate_name,
                        "score": max(0, 100 - ((index - 1) * 10)),
                        "match_level": "possible",
                        "matched_skills": [],
                        "missing_requirements": [],
                        "evidence_sources": evidence_sources,
                        "summary": "Review the retrieved evidence below; structured extraction was unavailable.",
                    }
                )
            result = {
                "assessment": "The model returned an unstructured response. A basic ranking is shown below.",
                "ranking": ranking,
            }

        if not isinstance(result, dict):
            result = {"assessment": "No structured assessment was available.", "ranking": []}
        if not isinstance(result.get("ranking"), list):
            result["ranking"] = []
        if not isinstance(result.get("assessment"), str):
            result["assessment"] = "No structured assessment was available."
        result["assessment"] = (
            "Results reflect only the retrieved top-K excerpts. Resumes not represented here were not assessed."
        )

        result["ranking"] = [
            candidate for candidate in result["ranking"] if isinstance(candidate, dict)
        ]
        for candidate in result["ranking"]:
            candidate["candidate_name"] = str(candidate.get("candidate_name", "Unknown candidate"))
            try:
                candidate["score"] = max(0, min(100, int(candidate.get("score", 0))))
            except (TypeError, ValueError):
                candidate["score"] = 0
            for field in ("matched_skills", "missing_requirements"):
                if not isinstance(candidate.get(field), list):
                    candidate[field] = []
                else:
                    candidate[field] = [
                        str(item) for item in candidate[field] if item is not None
                    ]
            if not isinstance(candidate.get("evidence_sources"), list):
                candidate["evidence_sources"] = []
            if not isinstance(candidate.get("summary"), str):
                candidate["summary"] = ""
            if candidate.get("match_level") not in {"strong", "possible", "no_match"}:
                candidate["match_level"] = "possible"

        result["ranking"].sort(
            key=lambda item: item.get("score", 0) if isinstance(item, dict) else 0,
            reverse=True,
        )
        for rank, candidate in enumerate(result["ranking"], start=1):
            if isinstance(candidate, dict):
                candidate["rank"] = rank

        retrieved_sources = {doc.metadata["source_file"] for doc in retrieved_docs}
        all_candidates: Dict[str, str] = {}
        for doc in self.documents:
            meta = doc.metadata
            all_candidates[meta["source_file"]] = meta["candidate_name"]
        result["not_assessed"] = [
            {"source_file": source_file, "candidate_name": candidate_name}
            for source_file, candidate_name in sorted(all_candidates.items())
            if source_file not in retrieved_sources
        ]

        return result, retrieved_docs