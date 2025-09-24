import re, time, json, html, requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from datetime import datetime
from typing import List, Dict

# Model config
MAX_RESULTS = 3
PER_SITE_TIMEOUT = 12
EXCERPT = 1000
USER_AGENT = "Mozilla/5.0 (compatible; ddgs-agent/1.0)"
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama2"

FEEDBACK_FILE = "feedback.jsonl"
CACHE_FILE = "answers_cache.json"
FEWSHOT_LIMIT = 6   

# Utility functions
def clean_text(t: str) -> str:
    t = html.unescape(t or "")
    t = t.replace("\r", "\n")
    t = re.sub(r"\s+", " ", t)
    return t.strip()

def fetch_url(url: str, timeout=PER_SITE_TIMEOUT) -> str:
    try:
        r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout)
        r.raise_for_status()
        soup = BeautifulSoup(r.text, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.extract()
        text = " ".join(x.get_text(separator=" ", strip=True) for x in soup.find_all(
            ["p","li","h1","h2","h3","h4","h5","h6","article","section","div"]))
        return clean_text(text)[:100000]
    except Exception:
        return ""

def ddg_search(query: str, max_results=MAX_RESULTS):
    with DDGS() as ddgs:
        results = list(ddgs.text(query, max_results=max_results, safesearch="moderate", timelimit="y"))
    cleaned = []
    for r in results:
        cleaned.append({
            "title": clean_text(r.get("title","")),
            "url": r.get("href",""),
            "snippet": clean_text(r.get("body",""))
        })
    return cleaned

def build_context_blocks(query: str, results):
    blocks = []
    for i, r in enumerate(results, 1):
        if not r["url"]:
            continue
        page_text = fetch_url(r["url"])
        if not page_text:
            page_text = r["snippet"] or ""
        if not page_text:
            continue
        blocks.append({
            "rank": i,
            "title": r["title"] or f"Result {i}",
            "url": r["url"],
            "text": page_text[:20000]
        })
    return blocks

def load_feedback_examples(n=FEWSHOT_LIMIT):
    ex = []
    try:
        with open(FEEDBACK_FILE, "r", encoding="utf-8") as f:
            for line in f:
                try:
                    ex.append(json.loads(line))
                except:
                    pass
    except FileNotFoundError:
        pass
    # Only keep approved examples for steering
    ex = [e for e in ex if e.get("approved") is True]
    return ex[-n:]

def compose_prompt(query: str, blocks, fewshot_examples):
    # fewshot examples for citation behavior
    fewshot = ""
    for e in fewshot_examples:
        fewshot += f"Q: {e['question']}\nA: {e['answer']}\n\n"

    parts = []
    for b in blocks:
        excerpt = b["text"][:EXCERPT]
        parts.append(f"[{b['rank']}] {b['title']} | {b['url']}\n{excerpt}\n")
    context = "\n\n".join(parts)

    system = (
        "Use only the provided web sources to answer. "
        "Keep answers concise and factual. "
        "Cite each claim with [n] where n is the source index. "
        "If information is missing or uncertain, reply: I don't know."
    )
    return f"{system}\n\n{fewshot}Sources:\n{context}\n\nQuestion: {query}\nAnswer with inline [n] citations:"

import json, time, requests

def ask_ollama_stream(prompt: str, retries=2, timeout=300):
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": True,
        "options": {
            "num_predict": 256,
            "temperature": 0.2,
            "top_p": 0.9
        }
    }
    last_err = None
    for attempt in range(retries + 1):
        try:
            with requests.post(OLLAMA_URL, json=payload, stream=True, timeout=timeout) as r:
                r.raise_for_status()
                parts = []
                for line in r.iter_lines(decode_unicode=True):
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                        if "response" in obj:
                            parts.append(obj["response"])
                        if obj.get("done"):
                            break
                    except Exception:
                        continue
                return "".join(parts).strip()
        except Exception as e:
            last_err = e
            time.sleep(1.5 * (attempt + 1))
    return f"I don't know. LLM backend timeout/unavailable ({last_err})."

def containment_guard(answer: str, blocks) -> bool:
    ctx = " ".join(b["text"] for b in blocks).lower()
    words = re.findall(r"[a-zA-Z0-9\-]{3,}", answer.lower())
    if not words:
        return False
    sample = words[:120]
    hits = sum(1 for w in sample if w in ctx)
    return (hits / max(1, len(sample))) >= 0.5

def load_cache() -> Dict[str,str]:
    try:
        return json.load(open(CACHE_FILE, "r", encoding="utf-8"))
    except:
        return {}

def save_cache(cache: Dict[str,str]):
    json.dump(cache, open(CACHE_FILE, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

def normalize_q(q: str) -> str:
    q = q.strip().lower()
    q = re.sub(r"\s+", " ", q)
    return q

def append_feedback(record: dict):
    with open(FEEDBACK_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

def answer_with_search(query: str):
    results = ddg_search(query, max_results=MAX_RESULTS)
    if not results:
        return None, [], "I don't know. (No search results)"
    blocks = build_context_blocks(query, results)
    if not blocks:
        return results, [], "I don't know. (Failed to retrieve readable content)"

    fewshot = load_feedback_examples()
    prompt = compose_prompt(query, blocks, fewshot)
    ans = ask_ollama_stream(prompt)

    if ans.startswith("I don't know. LLM backend timeout/unavailable") or not containment_guard(ans, blocks):
        links = "\n".join(f"[{b['rank']}] {b['title']} - {b['url']}" for b in blocks[:MAX_RESULTS])
        return results, blocks, f"I don't know. Unable to generate a grounded answer. Sources:\n{links}"

    return results, blocks, ans

from datetime import datetime, timezone

def main():
    cache = load_cache()
    print("DDGS live search agent with feedback. Type 'exit' to quit.\n")
    while True:
        q = input("Q: ").strip()
        if q.lower() == "exit":
            save_cache(cache)
            print("Bye.")
            break

        key = normalize_q(q)
        if key in cache:
            print("A (cached):", cache[key], "\n")
            continue

        t0 = time.time()
        results, blocks, ans = answer_with_search(q)
        latency = time.time() - t0
        print(f"A ({latency:.1f}s): {ans}\n")

        # Collect feedback
        fb = input("Approve? (y/n) ").strip().lower()
        record = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "question": q,
            "answer": ans,
            "latency_sec": round(latency, 2),
            "sources": results or [],
            "used_blocks": [{"rank": b["rank"], "title": b["title"], "url": b["url"]} for b in (blocks or [])],
            "approved": fb == "y"
        }
        if fb == "y":
            cache[key] = ans
            append_feedback(record)
            continue

        corrected = input("Provide corrected answer (or 'skip'): ").strip()
        if corrected and corrected.lower() != "skip":
            cache[key] = corrected
            record["corrected_answer"] = corrected
            record["approved"] = False
            append_feedback(record)

        save_cache(cache)

if __name__ == "__main__":
    main()
