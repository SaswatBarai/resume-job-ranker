#!/usr/bin/env python3
"""Embed scraped job listings + a resume, rank jobs by similarity, filter by stipend/work mode."""
import argparse
import json
import os
import re
import sys

import chromadb
from sentence_transformers import SentenceTransformer

from resume_roles import extract_text

CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "jobs"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def parse_stipend(stipend: str) -> tuple[int | None, int | None]:
    """Extract numeric min/max from a stipend string like '₹ 2,500 - 4,000 /month'."""
    nums = [int(n.replace(",", "")) for n in re.findall(r"[\d,]+", stipend or "")]
    if not nums:
        return None, None
    return min(nums), max(nums)


def get_chroma_client():
    return chromadb.PersistentClient(path=CHROMA_PATH)


def listing_text(listing: dict) -> str:
    skills = ", ".join(listing.get("skills") or [])
    return f"{listing['title']}. {listing.get('description', '')} Skills: {skills}"


def flatten_listings(all_results: dict) -> list[dict]:
    """Flatten {role: [listing, ...]} into a deduped list of listings tagged with their role."""
    listings_by_url = {}
    for role, role_listings in all_results.items():
        for listing in role_listings:
            if listing["url"] in listings_by_url:
                continue
            listing = dict(listing)
            listing["role"] = role
            listings_by_url[listing["url"]] = listing
    return list(listings_by_url.values())


def embed_and_index(listings: list[dict], model: SentenceTransformer, collection) -> int:
    if not listings:
        return 0

    ids = [l["url"] for l in listings]
    documents = [listing_text(l) for l in listings]
    embeddings = model.encode(documents, show_progress_bar=False, normalize_embeddings=True).tolist()

    metadatas = []
    for l in listings:
        stipend_min, stipend_max = parse_stipend(l.get("stipend", ""))
        metadatas.append({
            "title": l["title"],
            "company": l.get("company", ""),
            "url": l["url"],
            "stipend_min": stipend_min if stipend_min is not None else -1,
            "stipend_max": stipend_max if stipend_max is not None else -1,
            "work_mode": l.get("work_mode", ""),
            "role": l["role"],
        })

    collection.upsert(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)
    return len(listings)


def index_jobs(jobs_path: str, model: SentenceTransformer, collection) -> int:
    with open(jobs_path) as f:
        all_results = json.load(f)
    return embed_and_index(flatten_listings(all_results), model, collection)


def build_filter(min_stipend: int | None, work_mode: str | None) -> dict | None:
    clauses = []
    if min_stipend is not None:
        clauses.append({"stipend_max": {"$gte": min_stipend}})
    if work_mode:
        mode = "Remote" if work_mode == "remote" else "On-site"
        clauses.append({"work_mode": mode})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def rank_matches(
    model: SentenceTransformer,
    collection,
    resume_text: str,
    min_stipend: int | None = None,
    work_mode: str | None = None,
    top_k: int = 10,
) -> list[dict]:
    resume_embedding = model.encode([resume_text], normalize_embeddings=True).tolist()[0]
    where = build_filter(min_stipend, work_mode)

    results = collection.query(
        query_embeddings=[resume_embedding],
        n_results=top_k,
        where=where,
    )

    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    return [{**meta, "similarity": round(1 - dist, 4)} for meta, dist in zip(metadatas, distances)]


def main():
    parser = argparse.ArgumentParser(description="Rank scraped jobs by similarity to a resume, with optional filters.")
    parser.add_argument("resume", help="Path to resume file (.pdf or .docx)")
    parser.add_argument("--jobs", default="jobs_output.json", help="Path to scraped jobs JSON (default: jobs_output.json)")
    parser.add_argument("--min-stipend", type=int, help="Minimum stipend (numeric, e.g. 5000)")
    parser.add_argument("--work-mode", choices=["remote", "onsite", "hybrid"], help="Filter by work mode")
    parser.add_argument("--top-k", type=int, default=10, help="Number of ranked matches to show (default: 10)")
    args = parser.parse_args()

    if not os.path.isfile(args.resume):
        print(f"Error: file not found: {args.resume}", file=sys.stderr)
        sys.exit(1)
    if not os.path.isfile(args.jobs):
        print(f"Error: file not found: {args.jobs}", file=sys.stderr)
        sys.exit(1)

    print("Loading embedding model...", file=sys.stderr)
    model = SentenceTransformer(EMBEDDING_MODEL)

    client = get_chroma_client()
    collection = client.get_or_create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})

    print(f"Indexing jobs from {args.jobs}...", file=sys.stderr)
    count = index_jobs(args.jobs, model, collection)
    print(f"Indexed {count} listings.", file=sys.stderr)

    resume_text = extract_text(args.resume)
    if not resume_text.strip():
        print("Error: no text could be extracted from the resume.", file=sys.stderr)
        sys.exit(1)

    matches = rank_matches(model, collection, resume_text, args.min_stipend, args.work_mode, args.top_k)

    if not matches:
        print("No matching jobs found for the given filters.")
        return

    print(f"\nTop {len(matches)} matches for {os.path.basename(args.resume)}:\n")
    for i, match in enumerate(matches, 1):
        print(f"{i}. {match['title']} @ {match['company']}  (similarity: {match['similarity']:.3f})")
        print(f"   Role: {match['role']} | Work mode: {match['work_mode']}")
        print(f"   {match['url']}")
        print()


if __name__ == "__main__":
    main()
