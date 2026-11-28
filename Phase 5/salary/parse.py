"""Reads the six fields out of a pasted job post (plain rules plus the title embedding, no outside service).

Experience level, employment type, work mode, company size and country are found with keyword rules.
The job title is found with the same sentence model the network uses: every phrase of one to five words in the
first lines of the text that starts and ends with a word used in known titles is embedded, and the phrase closest
to a title the model knows is taken as the title (a longer phrase wins if it is nearly as close).
"""
import re

import numpy as np

from .features import COUNTRIES

ALIASES = {"usa": "United States", "u.s.": "United States", "u.s.a.": "United States", "united states of america": "United States",
           "uk": "United Kingdom", "u.k.": "United Kingdom", "britain": "United Kingdom", "england": "United Kingdom", "uae": "United Arab Emirates",
           "cairo": "Egypt", "alexandria": "Egypt", "london": "United Kingdom", "berlin": "Germany", "munich": "Germany", "dubai": "United Arab Emirates",
           "new york": "United States", "san francisco": "United States", "seattle": "United States", "toronto": "Canada", "paris": "France",
           "bangalore": "India", "bengaluru": "India", "riyadh": "Saudi Arabia", "amsterdam": "Netherlands", "sydney": "Australia",
           "zurich": "Switzerland", "madrid": "Spain", "dublin": "Ireland", "singapore": "Singapore", "tokyo": "Japan"}
EDGE_WORDS = set("a an the to of in for and or as at on with our we you is are be will join hiring seeking looking based role position team".split())
WORD = re.compile(r"[A-Za-z][A-Za-z+#./&-]*")


def _first(text, rules, default):
    for value, pattern in rules:
        m = re.search(pattern, text, flags=re.I)
        if m:
            return value, m.group(0).strip()
    return default, None


def parse_job_post(text, bundle, embedder):
    text = " ".join(str(text).split())
    found = {}
    years = re.search(r"(\d{1,2})\s*\+?\s*(?:-|to)?\s*\d{0,2}\s*\+?\s*(?:years?|yrs?)\b", text, flags=re.I)
    level, ev = _first(text, [("Executive", r"\b(head of|director|vice president|vp of|chief|executive)\b"),
                              ("Senior", r"\b(senior|sr\.?|lead|principal|staff)\b"),
                              ("Entry", r"\b(junior|jr\.?|entry[- ]level|intern(ship)?|graduate|trainee|fresh grad\w*)\b"),
                              ("Mid", r"\b(mid[- ]level|intermediate)\b")], None)
    if level is None and years:
        n = int(years.group(1))
        level, ev = ("Entry" if n <= 1 else "Mid" if n <= 4 else "Senior"), years.group(0)
    job = {"experience_level": level or "Mid"}
    found["experience_level"] = ev
    job["employment_type"], found["employment_type"] = _first(text, [("Part-time", r"\bpart[- ]time\b"), ("Freelance", r"\bfreelanc\w*"),
                                                                     ("Contract", r"\b(contract(or)?|fixed[- ]term|temporary)\b"),
                                                                     ("Full-time", r"\bfull[- ]time\b")], "Full-time")
    job["work_mode"], found["work_mode"] = _first(text, [("Hybrid", r"\bhybrid\b"), ("Remote", r"\b(remote(ly)?|work from home|wfh)\b"),
                                                         ("On-site", r"\b(on[- ]?site|in[- ]office|office[- ]based)\b")], "On-site")
    size, ev = _first(text, [("Small", r"\b(start[- ]?up|small (team|company|business))\b"),
                             ("Large", r"\b(enterprise|multinational|fortune 500|large (company|organi[sz]ation)|global (company|leader))\b")], None)
    emp = re.search(r"(\d[\d,]*)\s*\+?\s*employees", text, flags=re.I)
    if size is None and emp:
        n = int(emp.group(1).replace(",", ""))
        size, ev = ("Small" if n < 50 else "Large" if n >= 1000 else "Medium"), emp.group(0)
    job["company_size"], found["company_size"] = size or "Medium", ev

    low = text.lower()
    country, ev = None, None
    for name in sorted(COUNTRIES, key=len, reverse=True):
        if re.search(r"\b" + re.escape(name.lower()) + r"\b", low):
            country, ev = name, name
            break
    if country is None:
        for alias, name in ALIASES.items():
            if re.search(r"(?<![a-z])" + re.escape(alias) + r"(?![a-z])", low):
                country, ev = name, alias
                break
    job["country"], found["country"] = country or "United States", ev

    #the title: the phrase in the first lines that is closest to a known title
    words = WORD.findall(text)[:45]
    vocab = {w.lower() for t in bundle.titles for w in WORD.findall(t)} - EDGE_WORDS      # words that occur in known titles
    phrases = sorted({" ".join(words[i:i + n]) for n in range(1, 6) for i in range(len(words) - n + 1)
                      if words[i].lower() in vocab and words[i + n - 1].lower() in vocab})
    title, sim = text[:80], 0.0
    if phrases:
        sims = (embedder.vectors(phrases) @ bundle.title_vectors.T).max(axis=1)
        #a longer phrase wins over a shorter one if it is nearly as close ("Computer Vision Researcher" over "Researcher")
        best = max(range(len(phrases)), key=lambda i: float(sims[i]) + 0.06 * (len(phrases[i].split()) - 1) if sims[i] >= 0.72 else 0.0)
        if sims[best] >= 0.72:
            title, sim = phrases[best], float(sims[best])
    job["job_title"], found["job_title"] = title, title if sim else None
    return {"job": job, "found": found, "title_similarity": round(sim, 2)}
