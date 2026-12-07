import math
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass

from .data import FAQ, MODELS, load_faqs


METHODS = {
    "bm25": "BM25",
    "bge": "BGE",
    "rerank_afqmc": "BGE + MacBERT（通用匹配）",
    "rerank": "BGE + MacBERT（购物适配）",
}
DEFAULT_THRESHOLDS = {"bm25": 2.5, "bge": 0.55, "rerank_afqmc": 0.65, "rerank": 0.65}
BGE_PATH = MODELS / "bge"
MACBERT_PATH = MODELS / "macbert"
RERANKER_PATH = MODELS / "reranker"
AFQMC_RERANKER_PATH = MODELS / "reranker_afqmc"
RERANKERS = {"rerank_afqmc": AFQMC_RERANKER_PATH, "rerank": RERANKER_PATH}


@dataclass(frozen=True)
class Match:
    faq: FAQ
    score: float


# 字符 BM25
def terms(text):
    normalized = unicodedata.normalize("NFKC", text).casefold()
    tokens = []
    for segment in re.findall(r"[\u3400-\u9fff]+|[a-z0-9]+", normalized):
        if segment[0].isascii():
            tokens.append(segment)
        else:
            tokens.extend(segment)
            tokens.extend(segment[i:i + 2] for i in range(len(segment) - 1))
    return tokens


class BM25:
    def __init__(self, faqs, k1=1.4, b=0.75):
        self.faqs = faqs
        self.k1 = k1
        frequencies = [Counter(terms(faq.question)) for faq in faqs]
        lengths = [sum(counts.values()) for counts in frequencies]
        average_length = sum(lengths) / len(lengths)
        self.documents = [
            (counts, k1 * (1 - b + b * length / average_length))
            for counts, length in zip(frequencies, lengths)
        ]
        document_frequency = Counter(term for counts in frequencies for term in counts)
        self.idf = {
            term: math.log1p((len(faqs) - count + 0.5) / (count + 0.5))
            for term, count in document_frequency.items()
        }

    def rank(self, question, top_k):
        query_terms = sorted(set(terms(question)).intersection(self.idf))
        matches = []
        for faq, (counts, length_factor) in zip(self.faqs, self.documents):
            score = 0.0
            for term in query_terms:
                count = counts[term]
                if count:
                    score += self.idf[term] * count * (self.k1 + 1) / (count + length_factor)
            matches.append(Match(faq, score))
        return sorted(matches, key=lambda match: (-match.score, match.faq.id))[:top_k]


# 预训练模型推理
def torch_device(requested="auto"):
    import torch

    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("当前 Python 环境无法使用 CUDA。")
    return device


class BGEIndex:
    def __init__(self, faqs, device):
        from transformers import AutoModel, AutoTokenizer

        self.device = device
        self.faqs = faqs
        self.tokenizer = AutoTokenizer.from_pretrained(BGE_PATH, local_files_only=True)
        self.model = AutoModel.from_pretrained(BGE_PATH, local_files_only=True).to(device).eval()
        self.index = self.embed([faq.question for faq in faqs])

    def embed(self, texts):
        import torch
        from torch.nn.functional import normalize

        inputs = self.tokenizer(texts, padding=True, truncation=True, max_length=128, return_tensors="pt")
        with torch.inference_mode():
            vectors = self.model(**inputs.to(self.device)).last_hidden_state[:, 0]
            return normalize(vectors, p=2, dim=-1)

    def rank(self, question, top_k):
        scores = (self.index @ self.embed([question])[0]).tolist()
        matches = [Match(faq, score) for faq, score in zip(self.faqs, scores)]
        return sorted(matches, key=lambda match: (-match.score, match.faq.id))[:top_k]


class MacBERTReranker:
    def __init__(self, path, device):
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).to(device).eval()

    def rerank(self, question, candidates):
        import torch

        inputs = self.tokenizer(
            [question] * len(candidates),
            [match.faq.question for match in candidates],
            padding="max_length",
            truncation=True,
            max_length=64,
            return_tensors="pt",
        )
        with torch.inference_mode():
            scores = self.model(**inputs.to(self.device)).logits.softmax(dim=-1)[:, 1].tolist()
        matches = [Match(candidate.faq, score) for candidate, score in zip(candidates, scores)]
        return sorted(matches, key=lambda match: (-match.score, match.faq.id))


# 检索入口
def available_methods():
    methods = ["bm25"]
    if (BGE_PATH / "model.safetensors").is_file() and (BGE_PATH / "config.json").is_file():
        methods.append("bge")
        methods.extend(name for name, path in RERANKERS.items() if (path / "model.safetensors").is_file())
    return methods


class Engine:
    def __init__(self, faqs=None, device="auto"):
        self.faqs = load_faqs() if faqs is None else faqs
        self.device = device
        self.bm25 = BM25(self.faqs)
        self.bge = None
        self.rerankers = {}

    def rank(self, question, method, top_k=5):
        if not question.strip():
            return []
        if method == "bm25":
            return self.bm25.rank(question, top_k)
        if method != "bge" and method not in RERANKERS:
            raise ValueError(f"未知检索方法 {method}。")
        if self.bge is None:
            self.bge = BGEIndex(self.faqs, torch_device(self.device))
        candidates = self.bge.rank(question, top_k)
        if method == "bge":
            return candidates
        if method not in self.rerankers:
            self.rerankers[method] = MacBERTReranker(RERANKERS[method], torch_device(self.device))
        return self.rerankers[method].rerank(question, candidates)


def choose_answer(matches, threshold):
    if matches and matches[0].score >= threshold:
        return matches[0].faq
    return None
