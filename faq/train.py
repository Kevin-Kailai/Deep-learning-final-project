import argparse
import hashlib
import json
import math
import random
import tempfile
import time
from itertools import islice
from pathlib import Path

import torch
from filelock import FileLock
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from .checkpoint import restore_checkpoint, save_checkpoint
from .data import MODELS, RESULTS, Pair, load_afqmc_pairs, load_faqs, load_shopping_queries, write_json
from .retrieval import AFQMC_RERANKER_PATH, MACBERT_PATH, RERANKER_PATH, Engine, torch_device


MAX_LENGTH = 64


# 训练样本
def shopping_pairs(queries, engine):
    questions = {faq.id: faq.question for faq in engine.faqs}
    pairs = []
    for query in queries:
        if query.faq_id is not None:
            pairs.append(Pair(query.text, questions[query.faq_id], 1))
        candidates = engine.rank(query.text, "bge", top_k=5)
        mismatches = [match for match in candidates if match.faq.id != query.faq_id]
        for negative in mismatches[:2]:
            pairs.append(Pair(query.text, negative.faq.question, 0))
    return pairs


def batch_data(pairs, tokenizer, batch_size, shuffle, pin_memory, generator):
    encoded = tokenizer(
        [pair.left for pair in pairs], [pair.right for pair in pairs],
        padding="max_length", truncation=True, max_length=MAX_LENGTH, return_tensors="pt",
    )
    keys = list(encoded) + ["labels"]
    dataset = TensorDataset(*encoded.values(), torch.tensor([pair.label for pair in pairs]))
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle,
        pin_memory=pin_memory, generator=generator,
    )
    return keys, loader


def batch_inputs(keys, batch, device):
    return {key: tensor.to(device, non_blocking=True) for key, tensor in zip(keys, batch)}


# 训练与验证
def measure(model, keys, loader, device, amp):
    model.eval()
    loss = 0.0
    true_positives = false_positives = false_negatives = correct = count = 0
    with torch.inference_mode():
        for batch in loader:
            inputs = batch_inputs(keys, batch, device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                output = model(**inputs)
            labels = inputs["labels"]
            predictions = output.logits.argmax(dim=1)
            positive = predictions.eq(1)
            target = labels.eq(1)
            true_positives += (positive & target).sum().item()
            false_positives += (positive & ~target).sum().item()
            false_negatives += (~positive & target).sum().item()
            correct += predictions.eq(labels).sum().item()
            count += labels.numel()
            loss += output.loss.item() * labels.numel()
    precision = true_positives / max(1, true_positives + false_positives)
    recall = true_positives / max(1, true_positives + false_negatives)
    f1 = 2 * true_positives / max(1, 2 * true_positives + false_positives + false_negatives)
    return {"loss": loss / count, "accuracy": correct / count, "precision": precision, "recall": recall, "f1": f1}


def save_weights(model, tokenizer, destination):
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temporary:
        path = Path(temporary)
        model.save_pretrained(path, safe_serialization=True)
        tokenizer.save_pretrained(path)
        for artifact in sorted(path.iterdir(), key=lambda item: item.name == "model.safetensors"):
            artifact.replace(destination / artifact.name)


def train(train_pairs, dev_pairs, source, destination, checkpoint, args, device, learning_rate):
    tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        source, num_labels=2, local_files_only=True, weights_only=True,
    ).to(device)
    amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    generator = torch.Generator().manual_seed(args.seed)
    keys, train_loader = batch_data(train_pairs, tokenizer, args.batch_size, True, device.type == "cuda", generator)
    dev_keys, dev_loader = batch_data(
        dev_pairs, tokenizer, args.batch_size, False, device.type == "cuda", torch.Generator().manual_seed(args.seed),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, total_steps // 10, total_steps)
    data = [[(pair.left, pair.right, pair.label) for pair in split] for split in (train_pairs, dev_pairs)]
    run = {
        "stage": args.stage, "source": source.name, "dataset_sha256": hashlib.sha256(
            json.dumps(data, ensure_ascii=False).encode("utf-8")
        ).hexdigest(),
        "seed": args.seed, "epochs": args.epochs, "batch_size": args.batch_size,
        "max_length": MAX_LENGTH, "learning_rate": learning_rate, "device_type": device.type, "amp": amp,
    }
    progress = {
        "epoch": 1, "batch": 0, "accumulated_loss": 0.0, "seen": 0,
        "history": [], "best": (-1.0, -1.0), "best_epoch": 0,
        "sampler_rng": generator.get_state(), "elapsed_seconds": 0.0,
    }
    if args.resume:
        progress = restore_checkpoint(checkpoint, run, model, optimizer, scheduler, device)
        generator.set_state(progress["sampler_rng"])
        print(f"resume epoch={progress['epoch']} completed_batches={progress['batch']}", flush=True)
    started = time.perf_counter()
    last_save = started
    previous_seconds = progress["elapsed_seconds"]
    first_step = (progress["epoch"] - 1) * len(train_loader) + progress["batch"]
    training_pending = progress["epoch"] <= args.epochs
    for epoch in range(progress["epoch"], args.epochs + 1):
        model.train()
        completed = progress["batch"]
        for step, batch in enumerate(islice(train_loader, completed, None), completed + 1):
            inputs = batch_inputs(keys, batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                loss = model(**inputs).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            batch_size = inputs["labels"].numel()
            progress["accumulated_loss"] += loss.item() * batch_size
            progress["seen"] += batch_size
            progress["batch"] = step
            now = time.perf_counter()
            if step % 50 == 0:
                global_step = (epoch - 1) * len(train_loader) + step
                eta = (total_steps - global_step) * (now - started) / (global_step - first_step)
                average = progress["accumulated_loss"] / progress["seen"]
                print(f"epoch {epoch} | {step}/{len(train_loader)} | loss {average:.4f} | ETA {eta:.0f}s", flush=True)
            if now - last_save >= args.checkpoint_minutes * 60:
                progress["elapsed_seconds"] = previous_seconds + now - started
                save_checkpoint(checkpoint, run, progress, model, optimizer, scheduler, device)
                print(f"saved checkpoint epoch={epoch} batch={step}", flush=True)
                last_save = time.perf_counter()
        measured = measure(model, dev_keys, dev_loader, device, amp)
        progress["history"].append({
            "epoch": epoch, "train_loss": progress["accumulated_loss"] / progress["seen"], "validation": measured,
            "elapsed_seconds": round(previous_seconds + time.perf_counter() - started, 2),
        })
        print(json.dumps(progress["history"][-1], ensure_ascii=False), flush=True)
        score = (measured["f1"], measured["accuracy"])
        if score > progress["best"]:
            save_weights(model, tokenizer, destination)
            progress["best"] = score
            progress["best_epoch"] = epoch
        progress.update(epoch=epoch + 1, batch=0, accumulated_loss=0.0, seen=0, sampler_rng=generator.get_state())

    if training_pending:
        progress["elapsed_seconds"] = previous_seconds + time.perf_counter() - started
        save_checkpoint(checkpoint, run, progress, model, optimizer, scheduler, device)
    return {
        "stage": args.stage, "source": source.name, "checkpoint": destination.name,
        "train_pairs": len(train_pairs), "validation_pairs": len(dev_pairs),
        "seed": args.seed, "epochs": args.epochs, "best_epoch": progress["best_epoch"],
        "batch_size": args.batch_size, "max_length": MAX_LENGTH, "learning_rate": learning_rate,
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch_version": torch.__version__, "precision": "bfloat16" if amp else "float32",
        "training_seconds": round(progress["elapsed_seconds"], 2), "history": progress["history"],
        "checkpoint_minutes": args.checkpoint_minutes, "training_state": str(checkpoint.relative_to(MODELS))
        if checkpoint.is_relative_to(MODELS) else str(checkpoint),
    }


def main():
    parser = argparse.ArgumentParser(description="微调 MacBERT 句对匹配模型")
    parser.add_argument("--stage", choices=("afqmc", "shopping"), default="afqmc")
    parser.add_argument("--epochs", type=int, help="训练轮数，AFQMC 默认 2，购物适配默认 6")
    parser.add_argument("--batch-size", type=int, help="批大小，AFQMC 默认 32，购物适配默认 16")
    parser.add_argument("--train-limit", type=int, default=8000)
    parser.add_argument("--dev-limit", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--checkpoint-minutes", type=float, default=30)
    parser.add_argument("--resume", action="store_true", help="从本阶段最新的训练进度继续")
    args = parser.parse_args()
    default_epochs, default_batch_size = (6, 16) if args.stage == "shopping" else (2, 32)
    if args.epochs is None:
        args.epochs = default_epochs
    if args.batch_size is None:
        args.batch_size = default_batch_size
    if min(args.epochs, args.batch_size) < 1 or args.train_limit < 0 or args.dev_limit < 0:
        parser.error("训练轮数、批量大小与学习率要大于零。样本上限为零时使用完整数据。")
    if args.lr is not None and (not math.isfinite(args.lr) or args.lr <= 0):
        parser.error("学习率必须是有限正数。")
    if not math.isfinite(args.checkpoint_minutes) or args.checkpoint_minutes <= 0:
        parser.error("checkpoint 的保存间隔必须是正数。")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch_device(args.device)
    if args.stage == "shopping":
        source, destination, default_lr = AFQMC_RERANKER_PATH, RERANKER_PATH, 1e-5
        faqs = load_faqs()
        splits = load_shopping_queries(faqs)
        engine = Engine(faqs=faqs, device=str(device))
        train_pairs, dev_pairs = (shopping_pairs(splits[split], engine) for split in ("train", "dev"))
        del engine
    else:
        source, destination, default_lr = MACBERT_PATH, AFQMC_RERANKER_PATH, 2e-5
        train_pairs = load_afqmc_pairs("train", args.train_limit, args.seed)
        dev_pairs = load_afqmc_pairs("dev", args.dev_limit, args.seed)
    print(f"stage={args.stage} device={device} train={len(train_pairs)} dev={len(dev_pairs)}", flush=True)
    checkpoint = MODELS / "checkpoints" / args.stage / "latest.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(checkpoint.with_suffix(".lock"), timeout=0):
        history = train(train_pairs, dev_pairs, source, destination, checkpoint, args, device, args.lr or default_lr)
        write_json(RESULTS / f"training_{args.stage}.json", history)
    print(f"weights={destination} | checkpoint={checkpoint} | time={history['training_seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
