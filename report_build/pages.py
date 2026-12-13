import json, re, subprocess, sys
pdf = sys.argv[1]
n = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout).group(1))
norm = lambda s: re.sub(r"\s+", " ", s).strip()
pages = [norm(subprocess.run(["pdftotext", "-f", str(i), "-l", str(i), "-layout", pdf, "-"], capture_output=True, text=True).stdout) for i in range(1, n + 1)]
pages_nl = [norm(subprocess.run(["pdftotext", "-f", str(i), "-l", str(i), pdf, "-"], capture_output=True, text=True).stdout) for i in range(1, n + 1)]
abbr = max(i for i, p in enumerate(pages_nl) if "LIST OF ABBREVIATIONS" in p)
start = next(i for i in range(abbr + 1, n) if "CHAPTER 1" in pages_nl[i])
h = json.load(open("headings.json"))
res, missing = {}, []
for t in h["headings"] + h["captions"]:
    key = norm(t)[:60]
    hit = next((i for i in range(start, n) if key in pages_nl[i] or key in pages[i]), None)
    if hit is None: missing.append(t)
    else: res[t] = str(hit - start + 1)
print("prelim pages", start, "body pages", n - start, "missing", len(missing), missing[:5], file=sys.stderr)
print(json.dumps(res))
