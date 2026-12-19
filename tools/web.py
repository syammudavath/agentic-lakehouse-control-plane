import re

try:
    from ddgs import DDGS
except ImportError:
    from duckduckgo_search import DDGS


def run_web_search(query, max_results=5):
    clean_q = query.strip()
    # Optimize LinkedIn queries so DuckDuckGo returns public profile snippets
    if "linkedin" in clean_q.lower() and "site:" not in clean_q.lower():
        name_part = re.sub(
            r"(?i)\b(who is|check|on|linkedin|profile|search|find|for)\b|\?",
            "",
            clean_q,
        ).strip()
        if name_part:
            clean_q = f'site:linkedin.com "{name_part}"'

    with DDGS() as ddgs:
        results = list(ddgs.text(clean_q, max_results=max_results))

    return [
        {
            "title": r.get("title", ""),
            "url": r.get("href", ""),
            "snippet": r.get("body", ""),
        }
        for r in results
    ]
