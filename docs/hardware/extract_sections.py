"""Extract WMMA section text from RDNA3/RDNA4 ISA PDFs + strip AMD FP16 GEMM blog to text."""
from pypdf import PdfReader
import re
from html.parser import HTMLParser


class Strip(HTMLParser):
    def __init__(self):
        super().__init__()
        self.out = []
        self.skip = False

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.skip = True
        if tag in ("p", "br", "li", "h1", "h2", "h3", "h4", "tr"):
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.skip = False

    def handle_data(self, d):
        if not self.skip and d.strip():
            self.out.append(d.strip())


for name, pages in [("rdna3-isa.pdf", range(70, 78)), ("rdna4-isa.pdf", range(86, 100))]:
    r = PdfReader(fr"docs/hardware/sources/{name}")
    print(f"\n===== {name} WMMA section =====")
    for p in pages:
        t = r.pages[p].extract_text() or ""
        print(f"--- page {p+1} ---")
        print(" ".join(t.split())[:2600])

print("\n===== amd fp16 gemm blog (main text) =====")
html = open(r"docs\hardware\sources\amd-rdna-fp16-gemm.html", encoding="utf-8", errors="ignore").read()
s = Strip()
s.feed(html)
text = "\n".join(x for x in s.out if len(x) > 2)
# keep from first mention of WMMA/cooperative onward, cap length
idx = text.lower().find("wmma")
print(text[max(0, idx - 500): idx + 9000] if idx > 0 else text[:9000])
