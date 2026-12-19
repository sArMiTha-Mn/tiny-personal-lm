"""tinylm.py - tiny character-level GPT, trained from scratch (no pretrained weights, no RAG).
The SAME file is used in Colab and in VS Code, so answers are identical."""
import json, os, re
import torch
import torch.nn as nn
import torch.nn.functional as F


def normalize(q):
    q = q.lower().strip()
    q = re.sub(r"[?!.,]+", " ", q)
    return re.sub(r"\s+", " ", q).strip()


NOT_ASSIGNED = "Not assigned. This question is not in my data."
MIN_CONFIDENCE = 0.5


def words_of(text):
    return [w for w in normalize(text).replace("'", " ").split() if len(w) > 1]


def known_words_from(data):
    """All words used in your training questions. data = list of groups or dict of groups."""
    groups = list(data.values()) if isinstance(data, dict) else data
    return sorted({w for g in groups for q in g["questions"] for w in words_of(q)})


def prompt_of(q):
    return "Q:" + normalize(q) + "\nA:"


class Block(nn.Module):
    def __init__(self, d, h, drop):
        super().__init__()
        self.h, self.p = h, drop
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(C, dim=2)
        q, k, v = [t.view(B, T, self.h, C // self.h).transpose(1, 2) for t in (q, k, v)]
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.p if self.training else 0.0)
        x = x + self.drop(self.proj(a.transpose(1, 2).reshape(B, T, C)))
        return x + self.drop(self.mlp(self.ln2(x)))


class TinyGPT(nn.Module):
    def __init__(self, vocab, block, d=128, h=4, layers=4, drop=0.1):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(block, d)
        self.blocks = nn.ModuleList([Block(d, h, drop) for _ in range(layers)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)

    def forward(self, idx):
        T = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(T, device=idx.device))
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x))


class LM:
    """Wrapper: model + vocab. Always runs on CPU with greedy decoding (deterministic)."""
    def __init__(self, model, cfg):
        self.model = model.to("cpu").eval()
        self.cfg = cfg
        self.chars = cfg["chars"]  # index 0 = PAD, 1 = UNK
        self.stoi = {c: i for i, c in enumerate(self.chars)}
        self.known = set(cfg.get("known_words", []))

    def enc(self, s):
        return [self.stoi.get(c, 1) for c in s]

    @torch.no_grad()
    def answer(self, q):
        block = self.cfg["block"]
        ids, out = self.enc(prompt_of(q)), []
        for _ in range(block):
            ctx = torch.tensor([ids[-block:]])
            nxt = int(self.model(ctx)[0, -1].argmax())
            if nxt < 2 or self.chars[nxt] == "\n":
                break
            ids.append(nxt)
            out.append(self.chars[nxt])
        return "".join(out).strip()

    @torch.no_grad()
    def ask(self, q):
        """Use this for real questions. Returns NOT_ASSIGNED when the question is outside your data."""
        words = words_of(q)
        if not words or (self.known and any(w not in self.known for w in words)):
            return NOT_ASSIGNED
        block = self.cfg["block"]
        ids, out, lowest = self.enc(prompt_of(q)), [], 1.0
        for _ in range(block):
            p = F.softmax(self.model(torch.tensor([ids[-block:]]))[0, -1], dim=-1)
            nxt = int(p.argmax())
            if nxt < 2 or self.chars[nxt] == "\n":
                break
            lowest = min(lowest, float(p[nxt]))
            ids.append(nxt)
            out.append(self.chars[nxt])
        answer = "".join(out).strip()
        return answer if answer and lowest >= MIN_CONFIDENCE else NOT_ASSIGNED

    def save(self, folder):
        os.makedirs(folder, exist_ok=True)
        torch.save(self.model.state_dict(), os.path.join(folder, "model.pt"))
        with open(os.path.join(folder, "config.json"), "w", encoding="utf-8") as f:
            json.dump(self.cfg, f, ensure_ascii=False)

    @staticmethod
    def load(folder):
        with open(os.path.join(folder, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        data_file = os.path.join(folder, "personal_data.json")
        if "known_words" not in cfg and os.path.exists(data_file):
            with open(data_file, encoding="utf-8") as f:
                cfg["known_words"] = known_words_from(json.load(f))
        m = TinyGPT(len(cfg["chars"]), cfg["block"], cfg["d"], cfg["h"], cfg["layers"])
        m.load_state_dict(torch.load(os.path.join(folder, "model.pt"), map_location="cpu"))
        return LM(m, cfg)
