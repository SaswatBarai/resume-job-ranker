#!/usr/bin/env python3
"""Extract text from a resume (PDF/DOCX) and ask DeepSeek which job roles fit."""
import argparse
import json
import os
import sys

import requests
from dotenv import load_dotenv
from pypdf import PdfReader
from docx import Document

load_dotenv()

DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"

PROMPT = """You are a career advisor. Read the resume text below and suggest job roles \
this candidate should target.

Return ONLY valid JSON in this exact shape:
{{
  "roles": [
    {{"title": "...", "reason": "..."}},
    ...
  ]
}}

Suggest 3 to 6 roles, most relevant first.

Resume:
---
{resume_text}
---
"""


def extract_pdf_text(path: str) -> str:
    reader = PdfReader(path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def extract_docx_text(path: str) -> str:
    doc = Document(path)
    return "\n".join(p.text for p in doc.paragraphs)


def extract_text(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return extract_pdf_text(path)
    if ext == ".docx":
        return extract_docx_text(path)
    raise ValueError(f"Unsupported file type: {ext} (use .pdf or .docx)")


def suggest_roles(resume_text: str, model: str, api_key: str) -> dict:
    resp = requests.post(
        DEEPSEEK_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": model,
            "messages": [
                {"role": "user", "content": PROMPT.format(resume_text=resume_text)}
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.3,
        },
        timeout=60,
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    return json.loads(content)


def get_roles_for_resume(resume_path: str, model: str, api_key: str) -> list[dict]:
    """Extract resume text and return the list of suggested role dicts.
    Raises FileNotFoundError / ValueError / requests.HTTPError on failure.
    """
    if not os.path.isfile(resume_path):
        raise FileNotFoundError(resume_path)
    text = extract_text(resume_path)
    if not text.strip():
        raise ValueError("no text could be extracted from the resume")
    result = suggest_roles(text, model, api_key)
    return result.get("roles", [])


def main():
    parser = argparse.ArgumentParser(description="Suggest job roles from a resume via DeepSeek.")
    parser.add_argument("resume", help="Path to resume file (.pdf or .docx)")
    parser.add_argument("--model", default="deepseek-chat", help="DeepSeek model (default: deepseek-chat)")
    parser.add_argument("--json", action="store_true", help="Output as JSON")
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

    if args.json:
        print(json.dumps({"roles": roles}, indent=2, ensure_ascii=False))
        return

    if not roles:
        print("No roles returned.")
        return

    print(f"\nSuggested roles for {os.path.basename(args.resume)}:\n")
    for i, role in enumerate(roles, 1):
        print(f"{i}. {role.get('title', '?')}")
        if role.get("reason"):
            print(f"   {role['reason']}")
    print()


if __name__ == "__main__":
    main()
