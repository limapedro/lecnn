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
            self.out.append(" ".join(d.split()))


html = open(r"docs\hardware\sources\amd-rdna-fp16-gemm.html", encoding="utf-8", errors="ignore").read()
s = Strip()
s.feed(html)
text = "\n".join(s.out)
open(r"docs\hardware\sources\amd-rdna-fp16-gemm.txt", "w", encoding="utf-8").write(text)
for kw in ["The Target", "CU Mode and WGP Mode", "Where That Leaves Us", "Summary"]:
    i = text.find(kw, text.find(kw) + 1) if text.find(kw) >= 0 else -1
    # find second occurrence (body, not TOC)
    first = text.find(kw)
    second = text.find(kw, first + 1) if first >= 0 else -1
    start = second if second > 0 else first
    print(f"\n===== {kw} @ {start} =====")
    if start >= 0:
        print(text[start:start + 3500])
print("\n===== lines with TFLOPS / % =====")
for line in text.splitlines():
    if re.search(r"TFLOP|tflop|% of peak|% faster|% slower", line):
        print(line[:300])
