import argparse
import hashlib

import requests

from .data import write_json
from .retrieval import BGE_PATH, MACBERT_PATH


ENDPOINT = "https://modelscope.cn/api/v1/models"
TOKENIZER_FILES = ("config.json", "vocab.txt", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
WEIGHTS = {
    "bge": (
        "BAAI/bge-small-zh-v1.5", BGE_PATH, "model.safetensors",
        "354763b9b1357bc9c44f62c6be2276321081ed2567773608c0d0785b61d5a026",
    ),
    "macbert": (
        "hfl/chinese-macbert-base", MACBERT_PATH, "pytorch_model.bin",
        "db0506d985574b80c33eec1cf13bd4c130585568753175871095ca13dbad9e23",
    ),
}


# 模型文件的续传与校验
def valid_file(path, size, digest):
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as content:
        return hashlib.file_digest(content, "sha256").hexdigest() == digest


def download_file(session, repo, name, directory, size, digest):
    destination = directory / name
    if valid_file(destination, size, digest):
        return
    partial = destination.with_suffix(destination.suffix + ".part")
    for attempt in range(3):
        if valid_file(partial, size, digest):
            partial.replace(destination)
            print(f"{repo}/{name} verified", flush=True)
            return
        offset = partial.stat().st_size if partial.is_file() else 0
        if offset >= size:
            partial.unlink()
            offset = 0
        headers = {"Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            with session.get(
                f"{ENDPOINT}/{repo}/repo",
                params={"Revision": "master", "FilePath": name},
                headers=headers,
                stream=True,
                timeout=(10, 30),
            ) as response:
                response.raise_for_status()
                if response.status_code == 206:
                    if not response.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
                        raise ValueError(f"{name} 返回了错误的续传位置。")
                else:
                    offset = 0
                logged = offset
                with partial.open("ab" if offset else "wb") as output:
                    for chunk in response.iter_content(2**18):
                        output.write(chunk)
                        offset += len(chunk)
                        if offset - logged >= 32 * 2**20:
                            print(f"{name}: {offset / 2**20:.1f}/{size / 2**20:.1f} MiB", flush=True)
                            logged = offset
        except requests.RequestException:
            if attempt == 2:
                raise
            print(f"{name}: retrying from {offset:,} bytes", flush=True)
            continue
        if valid_file(partial, size, digest):
            partial.replace(destination)
            print(f"{repo}/{name} verified", flush=True)
            return
    raise ValueError(f"{name} 的下载大小或 SHA256 校验失败。")


def download_model(name, proxy):
    repo, directory, weight_file, expected_weight_hash = WEIGHTS[name]
    directory.mkdir(parents=True, exist_ok=True)
    with requests.Session() as session:
        if proxy:
            session.trust_env = False
            session.proxies.update(http=proxy, https=proxy)
        response = session.get(
            f"{ENDPOINT}/{repo}/repo/files",
            params={"Revision": "master", "Recursive": "False"},
            timeout=(10, 20),
        )
        response.raise_for_status()
        entries = {item["Name"]: item for item in response.json()["Data"]["Files"]}
        if entries[weight_file]["Sha256"] != expected_weight_hash:
            raise ValueError(f"{repo} 的镜像权重与发布者校验值不一致。")
        manifest = {}
        for filename in (*TOKENIZER_FILES, weight_file):
            metadata = entries[filename]
            size, digest = metadata["Size"], metadata["Sha256"]
            download_file(session, repo, filename, directory, size, digest)
            manifest[filename] = {"bytes": size, "sha256": digest}
        write_json(directory / "source.json", {"repository": repo, "provider": "ModelScope", "files": manifest})


def main():
    parser = argparse.ArgumentParser(description="通过 ModelScope 下载并校验公开模型权重")
    parser.add_argument("--model", choices=WEIGHTS, required=True)
    parser.add_argument("--proxy", metavar="URL")
    args = parser.parse_args()
    download_model(args.model, args.proxy)


if __name__ == "__main__":
    main()
