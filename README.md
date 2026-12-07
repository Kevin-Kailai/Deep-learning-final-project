# 简易购物自动问答系统

在终端进入 `run.py` 所在的项目目录。

## 1. 配置环境

```sh
conda create -n shopping-faq python=3.11 pip tk
conda activate shopping-faq
python -m pip install -r requirements.txt
```

## 2. 准备数据和基础权重

基础权重已下载时，跳过对应的 `assets` 命令。

```sh
python -X utf8 run.py data
python -X utf8 run.py assets --model bge
python -X utf8 run.py assets --model macbert
```

## 3. 训练与评估

```sh
python -X utf8 run.py train --stage afqmc --epochs 2 --batch-size 32 --train-limit 8000 --dev-limit 1000 --device auto
python -X utf8 run.py train --stage shopping --epochs 6 --batch-size 16 --device auto
python -X utf8 run.py evaluate --device auto
```

## 4. 启动问答

```sh
python -X utf8 run.py app
```
