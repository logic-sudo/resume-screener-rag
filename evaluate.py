import json
import time
from pathlib import Path
import pandas as pd

from rag_core import ResumeRAGPipeline

RESUMES_DIR = Path("data/resumes")
EVAL_FILE = Path("data/eval_dataset.json")


def evaluate_mode(pipeline: ResumeRAGPipeline, eval_data: list, mode: str) -> dict:
    recalls = []
    reciprocal_ranks = []
    latencies_ms = []

    for item in eval_data:
        query = item["query"]
        expected = set(item["relevant_candidates"])

        start = time.perf_counter()
        docs = pipeline.retrieve(query, mode=mode)
        elapsed_ms = (time.perf_counter() - start) * 1000
        latencies_ms.append(elapsed_ms)

        # Deduplicate retrieved candidate files in rank order
        retrieved_files = []
        for doc in docs:
            fname = doc.metadata["source_file"]
            if fname not in retrieved_files:
                retrieved_files.append(fname)

        # Recall@K
        hits = len(expected.intersection(set(retrieved_files)))
        recalls.append(hits / len(expected))

        # Mean Reciprocal Rank (MRR)
        rr = 0.0
        for rank, fname in enumerate(retrieved_files, start=1):
            if fname in expected:
                rr = 1.0 / rank
                break
        reciprocal_ranks.append(rr)

    return {
        "Mode": mode.upper(),
        "Candidate Recall@K": round(sum(recalls) / len(recalls), 3),
        "MRR": round(sum(reciprocal_ranks) / len(reciprocal_ranks), 3),
        "Avg Retrieval Latency (ms)": round(sum(latencies_ms) / len(latencies_ms), 2),
    }


def main():
    if not EVAL_FILE.exists():
        raise FileNotFoundError("Run `python generate_data.py` first to create sample resumes and eval data.")

    eval_data = json.loads(EVAL_FILE.read_text(encoding="utf-8"))
    pipeline = ResumeRAGPipeline(top_k=4)
    num_chunks = pipeline.ingest_directory(RESUMES_DIR)
    print(f"Indexed {num_chunks} section chunks across resumes.\n")

    results = [
        evaluate_mode(pipeline, eval_data, mode="basic"),
        evaluate_mode(pipeline, eval_data, mode="hybrid"),
    ]
    df = pd.DataFrame(results)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()