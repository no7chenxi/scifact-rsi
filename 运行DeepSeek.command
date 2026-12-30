#!/bin/zsh
set -e
cd "${0:A:h}"
echo '仅在希望付费运行 DeepSeek 时继续。按 Ctrl+C 可退出。'
if [[ ! -f run/items.jsonl ]]; then
  if [[ -f ../../work/data/data.tar.gz ]]; then
    python3 -B data_prep.py --archive ../../work/data/data.tar.gz
  else
    python3 -B data_prep.py
  fi
fi
echo '请使用 https://platform.deepseek.com/api_keys 创建的完整密钥，粘贴后按回车。'
python3 -B experiment.py --mode flash
python3 -B audit.py --mode flash
echo '已完成。请打开 run/flash/report.html 查看结果。'
