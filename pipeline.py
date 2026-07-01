#!/usr/bin/env python3
"""Extract job roles from a resume, scrape Internshala, embed into a vector DB, and write ranked matches."""
import argparse
import json
import os
import sys
from dataclasses import asdict

from sentence_transformers import SentenceTransformer

from resume_roles import get_roles_for_resume, extract_text
from jobs_scraper import scrape_role
from match_jobs import (
    get_chroma_client,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
    flatten_listings,
    embed_and_index,
    rank_matches,
)


def main():
    parser = argparse.ArgumentParser(description="Extract roles from a resume, scrape Internshala, and write ranked job matches.")
    parser.add_argument("resume", help="Path to resume file (.pdf or .docx)")
    parser.add_argument("--model", default="deepseek-chat", help="DeepSeek model (default: deepseek-chat)")
    parser.add_argument("--mode", choices=["internships", "jobs"], default="internships",
                        help="Search mode: internships (monthly stipend) or jobs (annual salary)")
    parser.add_argument("--max-pages", type=int, default=1, help="Pages per role (1 page ≈ 40 listings)")
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds between page requests")
    parser.add_argument("--min-stipend", type=int, help="Minimum stipend (numeric, e.g. 5000)")
    parser.add_argument("--work-mode", choices=["remote", "onsite", "hybrid"], help="Filter by work mode")
    parser.add_argument("--top-k", type=int, default=10, help="Number of ranked matches to keep (default: 10)")
    parser.add_argument("--output", "-o", default="final_matched.json",
                         help="Save ranked matches to file (JSON, default: final_matched.json)")
    args = parser.parse_args()

    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        print("Error: set the DEEPSEEK_API_KEY environment variable.", file=sys.stderr)
        sys.exit(1)

    try:
        roles = get_roles_for_resume(args.resume, args.model, api_key)
    except FileNotFoundError:
        print(f"Error: file not found: {args.resume}", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    if not roles:
        print("No roles suggested for this resume; nothing to scrape.", file=sys.stderr)
        sys.exit(1)

    role_titles = [r.get("title") for r in roles if r.get("title")]
    print(f"Suggested roles: {', '.join(role_titles)}", file=sys.stderr)

    all_results = {}
    for title in role_titles:
        print(f"\n{'='*60}", file=sys.stderr)
        print(f"  Scraping: {title} ({args.mode})", file=sys.stderr)
        print(f"{'='*60}", file=sys.stderr)
        try:
            listings = scrape_role(title, mode=args.mode, max_pages=args.max_pages, delay=args.delay)
        except Exception as e:
            print(f"  [!] Failed to scrape '{title}': {e}", file=sys.stderr)
            listings = []
        all_results[title] = [asdict(l) for l in listings]
        print(f"  Found {len(listings)} listings for '{title}'", file=sys.stderr)

    print("\nLoading embedding model...", file=sys.stderr)
    embed_model = SentenceTransformer(EMBEDDING_MODEL)

    client = get_chroma_client()
    collection = client.get_or_create_collection(COLLECTION_NAME, metadata={"hnsw:space": "cosine"})

    listings = flatten_listings(all_results)
    count = embed_and_index(listings, embed_model, collection)
    print(f"Embedded and indexed {count} listings.", file=sys.stderr)

    resume_text = extract_text(args.resume)
    matches = rank_matches(embed_model, collection, resume_text, args.min_stipend, args.work_mode, args.top_k)

    with open(args.output, "w") as f:
        json.dump(matches, f, indent=2, ensure_ascii=False)
    print(f"\nSaved {len(matches)} ranked matches to {args.output}", file=sys.stderr)

    client.delete_collection(COLLECTION_NAME)
    print("Cleared vector DB collection.", file=sys.stderr)


if __name__ == "__main__":
    main()
