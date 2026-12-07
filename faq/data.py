import argparse
import hashlib
import json
import random
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlretrieve


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
AFQMC = DATA / "raw" / "afqmc"
AFQMC_URL = "https://storage.googleapis.com/cluebenchmark/tasks/afqmc_public.zip"
AFQMC_FILE = DATA / "raw" / "afqmc_public.zip"
AFQMC_SPLITS = {"train": 34334, "dev": 4316, "test": 3861}


@dataclass(frozen=True)
class FAQ:
    id: str
    category: str
    question: str
    answer: str


@dataclass(frozen=True)
class Query:
    text: str
    faq_id: str | None


@dataclass(frozen=True)
class Pair:
    left: str
    right: str
    label: int


# 项目数据
def load_faqs():
    path = DATA / "faq.jsonl"
    faqs = [FAQ(**json.loads(line)) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(faqs) < 5 or len({faq.id for faq in faqs}) != len(faqs):
        raise ValueError("FAQ 需要至少五个条目，且编号必须唯一。")
    return faqs


def load_shopping_queries(faqs):
    groups = json.loads((DATA / "shopping_queries.json").read_text(encoding="utf-8"))
    ids = {faq.id for faq in faqs}
    seen = set()
    splits = {}
    for split in ("train", "dev", "test"):
        queries = []
        for faq_id, texts in groups[split].items():
            expected = None if faq_id == "out_of_scope" else faq_id
            if expected is not None and expected not in ids:
                raise ValueError(f"{split} 引用了不存在的 FAQ 编号 {expected}。")
            for text in texts:
                if not text.strip() or text.strip() in seen:
                    raise ValueError(f"购物问句为空或重复：{text!r}")
                seen.add(text.strip())
                queries.append(Query(text, expected))
        splits[split] = queries
    return splits


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, encoding="utf-8", mode="w", delete=False) as output:
        temp_path = Path(output.name)
        json.dump(value, output, ensure_ascii=False, indent=2)
        output.write("\n")
    temp_path.replace(path)


# AFQMC 下载与校验
def prepare_afqmc(archive, source):
    payloads = {}
    with zipfile.ZipFile(archive) as bundle:
        members = {Path(name).name: name for name in bundle.namelist() if not name.endswith("/")}
        for split, count in AFQMC_SPLITS.items():
            filename = f"{split}.json"
            data = bundle.read(members[filename])
            rows = [json.loads(line) for line in data.decode("utf-8-sig").splitlines() if line.strip()]
            if len(rows) != count:
                raise ValueError(f"{filename} 有 {len(rows)} 条，发布记录为 {count} 条。")
            for row in rows:
                if not all(isinstance(row.get(key), str) and row[key].strip() for key in ("sentence1", "sentence2")):
                    raise ValueError(f"{filename} 含有无效问句。")
                if split != "test" and str(row.get("label")) not in {"0", "1"}:
                    raise ValueError(f"{filename} 含有无效标签。")
            payloads[filename] = data

    AFQMC.mkdir(parents=True, exist_ok=True)
    for name, content in payloads.items():
        (AFQMC / name).write_bytes(content)
    manifest = {
        "source": source,
        "archive_bytes": archive.stat().st_size,
        "sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "rows": AFQMC_SPLITS,
    }
    write_json(AFQMC / "source.json", manifest)
    return manifest


def load_afqmc_pairs(split, limit, seed):
    if split not in {"train", "dev"}:
        raise ValueError("AFQMC 训练和验证需要可用标签。")
    path = AFQMC / f"{split}.json"
    if not path.is_file():
        raise FileNotFoundError("请先运行 python -m faq.data 准备 AFQMC。")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    pairs = [Pair(row["sentence1"], row["sentence2"], int(row["label"])) for row in rows]
    rng = random.Random(seed)
    if 0 < limit < len(pairs):
        positives = [pair for pair in pairs if pair.label == 1]
        negatives = [pair for pair in pairs if pair.label == 0]
        n_positive = round(limit * len(positives) / len(pairs))
        pairs = rng.sample(positives, n_positive) + rng.sample(negatives, limit - n_positive)
    rng.shuffle(pairs)
    return pairs


def main():
    parser = argparse.ArgumentParser(description="准备 CLUE AFQMC 数据")
    parser.add_argument("--archive", type=Path, default=AFQMC_FILE)
    parser.add_argument("--url", default=AFQMC_URL)
    args = parser.parse_args()
    if not args.archive.is_file():
        args.archive.parent.mkdir(parents=True, exist_ok=True)
        part = args.archive.with_suffix(".part")
        urlretrieve(args.url, part)
        manifest = prepare_afqmc(part, args.url)
        part.replace(args.archive)
    else:
        manifest = prepare_afqmc(args.archive, args.url)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
