import random
import tempfile
from pathlib import Path

import torch


# 训练进度保存与恢复
def save_checkpoint(path, run, progress, model, optimizer, scheduler, device):
    payload = {
        "format": 1,
        "run": run,
        "progress": progress,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "python_rng": random.getstate(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".part", delete=False) as output:
        temporary = Path(output.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def restore_checkpoint(path, run, model, optimizer, scheduler, device):
    if not path.is_file():
        raise FileNotFoundError(f"找不到续训文件 {path}。")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload["format"] != 1 or payload["run"] != run:
        raise ValueError("续训参数或数据与保存时不同，请使用原训练命令加 --resume。")
    model.load_state_dict(payload["model"])
    optimizer.load_state_dict(payload["optimizer"])
    scheduler.load_state_dict(payload["scheduler"])
    random.setstate(payload["python_rng"])
    torch.set_rng_state(payload["torch_rng"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(payload["cuda_rng"], device)
    return payload["progress"]
