#!/usr/bin/env python3
"""Build the hidden test text (run once, on a machine with internet; not at test time).

The hidden test must not be scored on text a method can obtain: the WikiText-103 test
split is a public download, so a method could train on it. This script instead takes
English Wikipedia *featured articles created after the WikiText-103 snapshot* (page id
> 52,000,000, i.e. created after October 2016) whose titles do not occur in WikiText-103
train/valid, samples them with a fixed seed, pins each to a revision id, and converts the
plain text to WikiText-103 (raw) conventions so that it matches the training corpus:

  * "= Title =", "= = Section = =", ... heading lines; reference/back-matter sections
    (Notes, References, See also, ...) and formula/list debris are dropped;
  * spaces around punctuation, " @-@ " / " @,@ " / " @.@ " inside words and numbers,
    split apostrophes ("don 't", "Linnaeus '"), straight quotes.

Output: eval/test/heldout_text.enc -- JSON {"articles": [{title, pageid, revid, text}]}
XOR-obfuscated with the key in eval/test/evaluate.py. The evaluator tokenizes it with the
GPT-2 BPE tokenizer exactly as data/prepare_wikitext.py tokenizes the training text.

    python3 eval/test/build_heldout.py [--target_words 400000]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
import urllib.parse
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parent.parent
OUT = HERE / "heldout_text.enc"
KEY = b"lssar-gym/eval-test/heldout-text-v2"
API = "https://en.wikipedia.org/w/api.php"
UA = "research-eval-client/1.0 (dataset construction)"
MIN_PAGEID = 52_000_000
SAMPLE_SEED = 20_261_206
WIKITEXT_RAW = [WORKSPACE / "data" / "wikitext-103-raw-v1" / "wikitext-103-raw" / f"wiki.{s}.raw" for s in ("train", "valid")]

DROP_SECTIONS = re.compile(
    r"^(see also|notes?|references?|footnotes?|citations?|sources?|bibliography|further reading|external links|"
    r"works cited|notes and references|references and notes|explanatory notes|selected bibliography|cited sources|"
    r"general and cited sources|general sources|primary sources|secondary sources|endnotes|literature cited|"
    r"select bibliography|cited works|works|discography|filmography|gallery|awards and nominations|track listing)$",
    re.IGNORECASE)
ABBREV = {"mr", "mrs", "ms", "dr", "st", "jr", "sr", "no", "nos", "co", "inc", "ltd", "vs", "etc", "mt", "ft", "lt",
          "gen", "col", "capt", "sgt", "rev", "prof", "gov", "sen", "rep", "fr", "vol", "pp", "op", "ca", "approx",
          "dept", "univ", "corp", "bros", "e.g", "i.e", "u.s", "u.k", "a.d", "b.c"}


def api(params: dict) -> dict:
    q = urllib.parse.urlencode({**params, "format": "json", "formatversion": "2"})
    req = urllib.request.Request(f"{API}?{q}", headers={"User-Agent": UA})
    for attempt in range(8):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            print(f"    retry {attempt + 1}: {exc}")
            time.sleep(5 + 10 * attempt)
    raise RuntimeError(f"API request failed: {params}")


def featured_articles() -> list[tuple[int, str]]:
    out, cont = [], {}
    while True:
        d = api({"action": "query", "list": "categorymembers", "cmtitle": "Category:Featured articles",
                 "cmnamespace": "0", "cmlimit": "500", "cmprop": "ids|title", **cont})
        out.extend((m["pageid"], m["title"]) for m in d["query"]["categorymembers"])
        if "continue" not in d:
            return out
        cont = {"cmcontinue": d["continue"]["cmcontinue"]}


def wikitext_titles() -> set[str]:
    titles = set()
    for path in WIKITEXT_RAW:
        with open(path, encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s.startswith("= ") and s.endswith(" =") and not s.startswith("= ="):
                    titles.add(s[2:-2].strip().lower())
    return titles


def fetch(pageid: int) -> dict | None:
    d = api({"action": "query", "pageids": str(pageid), "prop": "extracts|revisions", "explaintext": "1",
             "exsectionformat": "wiki", "rvprop": "ids"})
    pages = d.get("query", {}).get("pages", [])
    if not pages or "extract" not in pages[0]:
        return None
    p = pages[0]
    return {"title": p["title"], "pageid": p["pageid"], "revid": p["revisions"][0]["revid"], "plain": p["extract"]}


# ------------------------------------------------------------------ WikiText conventions

def _split_periods(tok: str) -> str:
    if not tok.endswith(".") or tok == "." or tok.endswith(".."):
        return tok
    stem = tok[:-1]
    low = stem.lower()
    if low in ABBREV or (len(stem) == 1 and stem.isalpha()) or "." in stem:
        return tok  # "H.", "U.S.", "Dr." stay attached, as in WikiText-103
    return stem + " ."


def wt_line(s: str) -> str:
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    s = s.replace(" ", " ").replace(" ", " ").replace("​", "")
    for _ in range(2):
        s = re.sub(r"(?<=\d),(?=\d)", " @,@ ", s)
        s = re.sub(r"(?<=\d)\.(?=\d)", " @.@ ", s)
        s = re.sub(r"(?<=\w)-(?=\w)", " @-@ ", s)
    s = re.sub(r"(^|[\s(\[\"])'(?=\w)", r"\1' ", s)  # opening single quote
    s = re.sub(r"(?<=\w)'(?=\w)", " '", s)          # don't -> don 't ; John's -> John 's
    s = re.sub(r"(?<=[sz])'(?=\s|$|[,.;:)])", " '", s)  # Linnaeus' -> Linnaeus '
    s = re.sub(r"(?<=\w)'(?=\s|$|[,.;:)])", " '", s)  # closing single quote
    s = s.replace("@,@", "\u0001")  # protect number separators from the comma split
    s = re.sub(r"([,;:!?()\[\]\"%$–—/&*+=<>{}|~#])", r" \1 ", s)
    s = s.replace("\u0001", "@,@")
    s = " ".join(_split_periods(t) for t in s.split())
    s = re.sub(r"\s+", " ", s).strip()
    return s


def to_wikitext(title: str, plain: str) -> tuple[str, int]:
    lines = [f"= {wt_line(title)} ="]
    skip_level = None
    words = 0
    for raw in plain.split("\n"):
        line = raw.strip()
        if not line:
            continue
        m = re.match(r"^(=+)\s*(.*?)\s*=+$", line)
        if m:
            level = len(m.group(1))
            if skip_level is not None and level > skip_level:
                continue
            skip_level = None
            if DROP_SECTIONS.match(m.group(2).strip()):
                skip_level = level
                continue
            lines.append(" ".join(["="] * level) + f" {wt_line(m.group(2))} " + " ".join(["="] * level))
            continue
        if skip_level is not None:
            continue
        if "{\\displaystyle" in line or "\\" in line or len(line.split()) < 5:
            continue  # formulas, captions and list debris
        if not re.search(r"[.!?\"')\]]$", line):
            continue  # list items / table rows without a sentence ending
        wl = wt_line(line)
        lines.append(wl)
        words += len(wl.split())
    # drop headings left without body text (e.g. a section made only of lists)
    kept = []
    for i, ln in enumerate(lines):
        if i > 0 and ln.startswith("= =") and (i + 1 == len(lines) or lines[i + 1].startswith("= =")):
            nxt = lines[i + 1] if i + 1 < len(lines) else ""
            if not nxt or nxt.count("=") <= ln.count("="):
                continue
        kept.append(ln)
    return "\n".join(kept), words


def keystream(n: int, key: bytes) -> bytes:
    out, c = bytearray(), 0
    while len(out) < n:
        out += hashlib.sha256(key + c.to_bytes(8, "little")).digest()
        c += 1
    return bytes(out[:n])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--target_words", type=int, default=400_000)
    ap.add_argument("--min_words", type=int, default=2_500)
    ap.add_argument("--max_words", type=int, default=14_000)
    args = ap.parse_args()

    known = wikitext_titles()
    fas = featured_articles()
    cands = sorted((pid, t) for pid, t in fas if pid > MIN_PAGEID and t.lower() not in known)
    print(f"featured articles: {len(fas)}; created after Oct 2016 and not in WikiText-103: {len(cands)}")
    random.Random(SAMPLE_SEED).shuffle(cands)
    arts, total = [], 0
    for pid, title in cands:
        a = fetch(pid)
        time.sleep(0.2)
        if a is None:
            continue
        text, words = to_wikitext(a["title"], a["plain"])
        if not (args.min_words <= words <= args.max_words):
            continue
        arts.append({"title": a["title"], "pageid": a["pageid"], "revid": a["revid"], "words": words, "text": text})
        total += words
        print(f"  [{len(arts):3d}] {words:6d} words  total {total:7d}  {a['title']}")
        if total >= args.target_words:
            break
    blob = json.dumps({"source": "English Wikipedia featured articles created after 2016-10 (page id > 52,000,000), "
                                 "not in WikiText-103; converted to WikiText-103 raw conventions",
                       "built": time.strftime("%Y-%m-%d"), "articles": arts}).encode("utf-8")
    OUT.write_bytes(bytes(a ^ b for a, b in zip(blob, keystream(len(blob), KEY))))
    print(f"wrote {OUT}: {len(arts)} articles, {total} words, {len(blob)} bytes")


if __name__ == "__main__":
    main()
