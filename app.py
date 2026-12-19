"""Local web app for the tiny personal model.  Run:  python app.py   then open http://127.0.0.1:5000"""
import json, os, threading, time, traceback
import torch
import torch.nn.functional as F
from flask import Flask, jsonify, request, send_from_directory
from tinylm import LM, normalize, prompt_of

NOT_ASSIGNED = "Not assigned. This question is not in my data."
MIN_CONFIDENCE = 0.5

here = os.path.dirname(os.path.abspath(__file__))
lm = LM.load(here)
lock = threading.Lock()
app = Flask(__name__)


def words_of(text):
    return [w for w in normalize(text).replace("'", " ").split() if len(w) > 1]


def load_groups():
    with open(os.path.join(here, "personal_data.json"), encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        return [{"topic": k.replace("_", " ").title(), "questions": v["questions"]} for k, v in data.items()]
    return [{"topic": f"Topic {i + 1}", "questions": g["questions"]} for i, g in enumerate(data)]


GROUPS = load_groups()
KNOWN_WORDS = {w for g in GROUPS for q in g["questions"] for w in words_of(q)}


def result(answer, assigned, confidence=0.0, unknown=None):
    return {"answer": answer, "assigned": assigned,
            "confidence": round(confidence, 3), "unknown": unknown or []}


@torch.no_grad()
def answer_checked(question):
    words = words_of(question)
    if not words:
        return result(NOT_ASSIGNED, False)
    unknown = [w for w in words if w not in KNOWN_WORDS]
    if unknown:  # check 1: every word must appear in your training questions
        return result(NOT_ASSIGNED, False, unknown=unknown)
    block = lm.cfg["block"]  # check 2: model must be confident about every character
    ids, out, lowest = lm.enc(prompt_of(question)), [], 1.0
    for _ in range(block):
        p = F.softmax(lm.model(torch.tensor([ids[-block:]]))[0, -1], dim=-1)
        nxt = int(p.argmax())
        if nxt < 2 or lm.chars[nxt] == "\n":
            break
        lowest = min(lowest, float(p[nxt]))
        ids.append(nxt)
        out.append(lm.chars[nxt])
    answer = "".join(out).strip()
    if not answer or lowest < MIN_CONFIDENCE:
        return result(NOT_ASSIGNED, False, lowest)
    return result(answer, True, lowest)


@app.get("/")
def index():
    return send_from_directory(here, "index.html")


@app.get("/health")
def health():
    return jsonify(ok=True, topics=len(GROUPS))


@app.get("/data")
def data():
    return jsonify(groups=GROUPS)


@app.get("/info")
def info():
    return jsonify(parameters=sum(p.numel() for p in lm.model.parameters()),
                   vocab=len(lm.chars), known_words=len(KNOWN_WORDS),
                   topics=len(GROUPS), questions=sum(len(g["questions"]) for g in GROUPS))


@app.post("/ask")
def ask():
    try:
        question = ((request.get_json(silent=True) or {}).get("question") or "").strip()
        if not question:
            return jsonify(error="Type a question first."), 400
        start = time.perf_counter()
        with lock:
            res = answer_checked(question)
        res["ms"] = round((time.perf_counter() - start) * 1000)
        return jsonify(res)
    except Exception as e:  # always answer with JSON so the page can show the problem
        traceback.print_exc()
        return jsonify(error=f"Server error: {e}"), 500


if __name__ == "__main__":
    print("Open http://127.0.0.1:5000 in your browser")
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)
