#!/usr/bin/env python3
"""Says how much a text sounds like AI wrote it. It runs on your own machine,
and the text never leaves it.

    python3 sounds_like_ai.py post.txt
    cat post.txt | python3 sounds_like_ai.py
    python3 sounds_like_ai.py --json post.txt
    python3 sounds_like_ai.py --web          a page with a text box, on this machine only

It exits with 1 if a text sounds like AI, so a script can stop there.
A score is a hint, not proof of who wrote a text.
"""
import html
import json
import math
import pathlib
import re
import sys

import numpy as np
import onnxruntime
from tokenizers import Tokenizer

HERE = pathlib.Path(__file__).resolve().parent / "model"
SET = json.loads((HERE / "settings.json").read_text())
FEWEST = 40     # words; below this there is too little to judge
WINDOW = 105    # words the model reads at a time

_tokens = Tokenizer.from_file(str(HERE / "tokenizer.json"))
_model = onnxruntime.InferenceSession(str(HERE / "model.onnx"), providers=["CPUExecutionProvider"])


def clean(text):
    """Remove code, links and formatting, so only the words count."""
    text = html.unescape(text).replace("\r", "").replace("\u00a0", " ")
    for a, b in (("’", "'"), ("‘", "'"), ("“", '"'), ("”", '"')):
        text = text.replace(a, b)
    text = re.sub(r"```.*?```", "\n", text, flags=re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"(?m)^\s*(#+|[-*•>|]|\d+\.)\s*", "", text)
    text = re.sub(r"[*_`]+", "", text)
    text = text.replace("—", " - ").replace("–", "-").replace(" -- ", " - ")
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n", text).strip()


def _raw(texts):
    rows = [[0] + _tokens.encode(t).ids[:158] + [2] for t in texts]
    out = []
    for i in range(0, len(rows), 8):
        part = rows[i:i + 8]
        width = max(map(len, part))
        ids = np.array([r + [1] * (width - len(r)) for r in part], dtype=np.int64)
        mask = np.array([[1] * len(r) + [0] * (width - len(r)) for r in part], dtype=np.int64)
        answer = _model.run(None, {"input_ids": ids, "attention_mask": mask})[0]
        out += (answer[:, 1] - answer[:, 0]).tolist()
    return out


def _percent(raw):
    """50 is the line. It's set so that about 1 in 50 human texts lands above it."""
    return round(100 / (1 + math.exp(-(raw - SET["line"]) * SET["slope"])))


def check(text):
    words = clean(text).split()
    if len(words) < FEWEST:
        return {"score": None, "words": len(words), "ai": None, "parts": []}
    count = 1 if len(words) <= WINDOW * 1.35 else -(-len(words) // WINDOW)
    parts = [" ".join(words[len(words) * i // count:len(words) * (i + 1) // count]) for i in range(count)]
    raws = _raw(parts)
    score = _percent(sum(raws) / len(raws))
    return {"score": score, "words": len(words), "ai": score >= 50,
            "parts": [{"score": _percent(r), "text": p} for p, r in zip(parts, raws)]}


def verdict(r):
    if r["score"] is None:
        return f"Too short to judge ({r['words']} words, it needs {FEWEST})"
    return "Sounds like AI" if r["ai"] else "Sounds like a person"


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Sounds like AI?</title><style>
:root{color-scheme:light dark;--line:light-dark(#d8d8d2,#3a3a37);--ai:light-dark(#b3261e,#ff8a80);--ok:light-dark(#1c6b3a,#7fd6a0)}
body{font:18px/1.5 system-ui,sans-serif;max-width:760px;margin:0 auto;padding:40px 20px;background:light-dark(#fff,#181817);color:light-dark(#1b1b19,#eeeeea)}
h1{font-size:34px;margin:0 0 4px}p{margin:0 0 20px}
textarea{width:100%;height:300px;box-sizing:border-box;font:inherit;padding:16px;border:1px solid var(--line);border-radius:10px;background:transparent;color:inherit}
button{font:600 18px system-ui;margin:14px 0 26px;padding:12px 26px;border:0;border-radius:10px;background:light-dark(#1b1b19,#eeeeea);color:light-dark(#fff,#181817);cursor:pointer}
#n{font-size:64px;font-weight:700;line-height:1;font-variant-numeric:tabular-nums}#v{font-size:24px;font-weight:600;margin:4px 0 20px}
.ai{color:var(--ai)}.ok{color:var(--ok)}.part{border-top:1px solid var(--line);padding:12px 0;display:grid;grid-template-columns:64px 1fr;gap:12px}.part b{font-variant-numeric:tabular-nums}
</style><h1>Does it sound like AI?</h1><p>It's checked on this machine. The text isn't sent anywhere.</p>
<textarea id="t" aria-label="Your text" placeholder="Paste a text of 40 words or more"></textarea><br><button id="b">Check it</button>
<div id="r" aria-live="polite"></div><script>
const $=i=>document.getElementById(i),el=(t,c,x)=>{const e=document.createElement(t);e.className=c;e.textContent=x;return e};
$('b').onclick=async()=>{const d=await(await fetch('/check',{method:'POST',headers:{'Content-Type':'text/plain'},body:$('t').value})).json();
const r=$('r');r.replaceChildren();const c=d.ai?'ai':'ok';
if(d.score!==null){const n=el('div',c,d.score+'%');n.id='n';r.append(n)}
const v=el('div',d.score===null?'':c,d.verdict);v.id='v';r.append(v);
if(d.parts.length>1)for(const p of d.parts){const x=el('div','part','');x.append(el('b',p.score>=50?'ai':'ok',p.score+'%'),el('span','',p.text));r.append(x)}};
</script></html>"""


def web(port=8765):
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Page(BaseHTTPRequestHandler):
        def _send(self, body, kind):
            self.send_response(200)
            self.send_header("Content-Type", kind + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(PAGE.encode(), "text/html")

        def do_POST(self):
            size = min(int(self.headers.get("Content-Length") or 0), 1_000_000)
            found = check(self.rfile.read(size).decode("utf-8", "replace"))
            self._send(json.dumps({**found, "verdict": verdict(found)}).encode(), "application/json")

        def log_message(self, *_):
            pass

    print(f"Open http://127.0.0.1:{port}  (Ctrl+C stops it)")
    try:
        HTTPServer(("127.0.0.1", port), Page).serve_forever()
    except KeyboardInterrupt:
        pass


def main():
    names = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--help" in sys.argv or (sys.stdin.isatty() and len(sys.argv) == 1):
        sys.exit(__doc__)
    if "--web" in sys.argv:
        return web()
    texts = {n: pathlib.Path(n).read_text(encoding="utf-8") for n in names} or {"text": sys.stdin.read()}
    results = {n: check(t) for n, t in texts.items()}
    if "--json" in sys.argv:
        print(json.dumps(results, indent=2, ensure_ascii=False))
    else:
        for n, r in results.items():
            print(f"{'  --' if r['score'] is None else str(r['score']).rjust(3) + '%'}  {verdict(r)}  {n}")
            if r["ai"] and len(r["parts"]) > 1:
                for p in sorted(r["parts"], key=lambda p: -p["score"])[:3]:
                    print(f"      {p['score']}%  {p['text'][:110]}...")
    sys.exit(1 if any(r["ai"] for r in results.values()) else 0)


if __name__ == "__main__":
    main()
