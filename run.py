import argparse
import runpy
import sys
from pathlib import Path


# 项目本地依赖与程序入口
def main():
    root = Path(__file__).resolve().parent
    commands = ["app", "train", "evaluate", "data", "assets"]
    if (root / "faq" / "backup.py").is_file():
        commands.append("backup")
    parser = argparse.ArgumentParser(description="运行购物 FAQ 项目")
    parser.add_argument("command", nargs="?", default="app", choices=commands)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    packages = root / ".cache" / "gui-vlm-packages"
    if packages.is_dir():
        sys.path.insert(0, str(packages))
    sys.argv = [f"faq.{args.command}", *args.arguments]
    runpy.run_module(f"faq.{args.command}", run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
