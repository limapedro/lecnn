"""Scan the downloaded RDNA ISA PDFs for matrix/low-precision instruction facts.
Usage: python docs/hardware/extract_isa_facts.py"""
from pypdf import PdfReader
import re, glob, sys

KEYWORDS = ["wmma", "mfma", "v_dot", "dot4", "fp8", "int4", "e4m3", "matrix core",
            "ai accelerator", "scaled", "pk_fma", "pack"]

for path in sorted(glob.glob(r"docs/hardware/sources/rdna*.pdf")):
    r = PdfReader(path)
    print(f"== {path}: {len(r.pages)} pages")
    hits = {kw: 0 for kw in KEYWORDS}
    sample = {}
    for i, page in enumerate(r.pages):
        try:
            t = page.extract_text() or ""
        except Exception:
            continue
        low = t.lower()
        for kw in KEYWORDS:
            c = low.count(kw)
            if c:
                hits[kw] += c
                if kw not in sample:
                    m = re.search(r".{0,80}" + re.escape(kw) + r".{0,140}", t, re.I | re.S)
                    if m:
                        sample[kw] = (i + 1, " ".join(m.group(0).split())[:220])
    for kw, c in hits.items():
        if c:
            pg, txt = sample.get(kw, ("?", ""))
            print(f"  {kw}: {c} (first p.{pg}: {txt})")
    sys.stdout.flush()
