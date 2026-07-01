#!/usr/bin/env python3
"""Scrape Internshala for internship/job listings matching given roles, using Scrapling."""

import argparse
import json
import os
import sys
import re
import time
from dataclasses import dataclass, field, asdict
from typing import Optional

from scrapling.fetchers import StealthyFetcher


@dataclass
class Listing:
    title: str
    company: str
    url: str
    stipend: str = ""
    location: str = ""
    skills: list[str] = field(default_factory=list)
    description: str = ""
    posted: str = ""
    duration: str = ""
    work_mode: str = ""

    def __str__(self):
        parts = [
            f"**{self.title}** @ {self.company}",
            f"   {self.location} | {self.stipend}",
            f"   Skills: {', '.join(self.skills[:5])}" if self.skills else "",
            f"   Posted: {self.posted}",
            f"   {self.url}",
        ]
        return "\n".join(p for p in parts if p)


def slugify(role: str) -> str:
    """Convert a job role to an Internshala URL slug."""
    return re.sub(r"[^a-z0-9]+", "-", role.lower()).strip("-")


def scrape_role(
    role: str,
    mode: str = "internships",
    max_pages: int = 1,
    delay: float = 1.0,
) -> list[Listing]:
    """
    Scrape Internshala for a single role.

    Args:
        role: Job role title (e.g. "Backend Engineer")
        mode: "internships" or "jobs"
        max_pages: Number of pages to scrape (1 page ≈ 40 listings)
        delay: Seconds to wait between page requests
    """
    slug = slugify(role)

    if mode == "jobs":
        search_url = f"https://internshala.com/jobs/{slug}-jobs/"
    else:
        search_url = f"https://internshala.com/internships/{slug}-internship/"

    listings: list[Listing] = []

    for page_num in range(1, max_pages + 1):
        url = search_url if page_num == 1 else f"{search_url}page-{page_num}/"

        try:
            page = StealthyFetcher.fetch(url, headless=True, network_idle=True)
        except Exception as e:
            print(f"  [!] Error fetching {url}: {e}", file=sys.stderr)
            continue

        if page.status not in (200, 301, 302):
            print(f"  [!] Status {page.status} for {url}", file=sys.stderr)
            continue

        cards = page.css(".individual_internship")
        if not cards:
            print(f"  [-] No listings found on page {page_num}", file=sys.stderr)
            break

        for card in cards:
            title_el = card.css("a.job-title-href::text").get()
            if not title_el:
                title_el = card.css(".heading_4_5::text").get()
            title = title_el.strip() if title_el else ""

            company_el = card.css(".company-name::text").get()
            if not company_el:
                company_el = card.css(".heading_6.company_name::text").get()
            company = company_el.strip() if company_el else ""

            link_el = card.css("a.job-title-href::attr(href)").get()
            if not link_el:
                link_el = card.css("a::attr(href)").get()
            url = f"https://internshala.com{link_el}" if link_el and link_el.startswith("/") else (link_el or "")

            stipend_el = card.css(".stipend::text").get()
            stipend = stipend_el.strip() if stipend_el else ""

            location_el = card.css(".row-1-item.locations a::text").get()
            if not location_el:
                location_el = card.css(".row-1-item.locations span::text").get()
            location = location_el.strip() if location_el else ""

            # Skills
            skill_texts = card.css(".job_skill::text").getall()
            skills = [s.strip() for s in skill_texts if s and s.strip()]

            desc_el = card.css(".about_job .text::text").get()
            description = desc_el.strip()[:200] if desc_el else ""

            posted_el = card.css(".color-labels span::text").get()
            posted = posted_el.strip() if posted_el else ""

            duration_el = card.css(".row-1-item:last-child span::text").get()
            duration = duration_el.strip() if duration_el else ""

            work_mode = "Remote" if "work from home" in (location or "").lower() else "On-site"

            if title:
                listings.append(Listing(
                    title=title,
                    company=company,
                    url=url,
                    stipend=stipend,
                    location=location,
                    skills=skills,
                    description=description,
                    posted=posted,
                    duration=duration,
                    work_mode=work_mode,
                ))

        if page_num < max_pages:
            time.sleep(delay)

    return listings


def main():
    parser = argparse.ArgumentParser(description="Scrape Internshala for jobs matching given roles.")
    parser.add_argument("roles", nargs="*", help="Job roles to search for (e.g. 'Backend Engineer'). If omitted, uses predefined list.")
    parser.add_argument("--mode", choices=["internships", "jobs"], default="internships",
                        help="Search mode: internships (monthly stipend) or jobs (annual salary)")
    parser.add_argument("--max-pages", type=int, default=1, help="Pages per role (1 page ≈ 40 listings)")
    parser.add_argument("--delay", type=float, default=1.0, help="Seconds between page requests")
    parser.add_argument("--json", action="store_true", help="Output as JSON")
    parser.add_argument("--output", "-o", help="Save output to file (JSON)")
    args = parser.parse_args()

    roles = args.roles or [
        "Backend Engineer",
        "Full Stack Developer",
        "DevOps Engineer",
        "Software Engineer",
        "Site Reliability Engineer",
        "Machine Learning Engineer",
    ]

    all_results = {}

    for role in roles:
        print(f"\n{'='*60}", file=sys.stderr)
        print(f"  Scraping: {role} ({args.mode})", file=sys.stderr)
        print(f"{'='*60}", file=sys.stderr)

        listings = scrape_role(role, mode=args.mode, max_pages=args.max_pages, delay=args.delay)
        all_results[role] = [asdict(l) for l in listings]

        print(f"\n  Found {len(listings)} listings for '{role}'\n", file=sys.stderr)

        if not args.json:
            for i, listing in enumerate(listings[:10], 1):
                print(f"  {i}. {listing.title} @ {listing.company}")
                print(f"     {listing.location or 'N/A'} | {listing.stipend or 'N/A'}")
                skills_line = f"     Skills: {', '.join(listing.skills[:5])}" if listing.skills else ""
                print(skills_line)
                print(f"     Posted: {listing.posted}")
                print(f"     {listing.url}")
                print()

            if len(listings) > 10:
                print(f"  ... and {len(listings) - 10} more listings\n")

    if args.json or args.output:
        output = json.dumps(all_results, indent=2, ensure_ascii=False)
        if args.output:
            with open(args.output, "w") as f:
                f.write(output)
            print(f"\nSaved to {args.output}", file=sys.stderr)
        if args.json:
            print(output)
    else:
        # Print summary
        print(f"\n{'='*60}")
        print(f"  SUMMARY")
        print(f"{'='*60}")
        for role, listings in all_results.items():
            print(f"  {role}: {len(listings)} listings")


if __name__ == "__main__":
    main()
