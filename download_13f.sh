#!/bin/bash
# SEC 13F 全史断点续传下载器。可随时重复运行：已完成的按 size 跳过，未完成的 curl -C - 续传。
# 用法: bash download_13f.sh   （可选 export SEC_UA="你的名字 你的邮箱"）
set -u
UA="${SEC_UA:-GTF-Bench-research academic-contact@example.edu}"
HERE="$(cd "$(dirname "$0")" && pwd)"
CACHE="$HERE/sec13f_cache"
BASE="https://www.sec.gov/files/structureddata/data/form-13f-data-sets"
mkdir -p "$CACHE"

# 53 季，按时间顺序（2013Q2 → 2026Q1）。前段 qN 格式，后段日期区间格式。
TAGS="2013q2 2013q3 2013q4 2014q1 2014q2 2014q3 2014q4 2015q1 2015q2 2015q3 2015q4 \
2016q1 2016q2 2016q3 2016q4 2017q1 2017q2 2017q3 2017q4 2018q1 2018q2 2018q3 2018q4 \
2019q1 2019q2 2019q3 2019q4 2020q1 2020q2 2020q3 2020q4 2021q1 2021q2 2021q3 2021q4 \
2022q1 2022q2 2022q3 2022q4 2023q1 2023q2 2023q3 2023q4 \
01jan2024-29feb2024 01mar2024-31may2024 01jun2024-31aug2024 01sep2024-30nov2024 \
01dec2024-28feb2025 01mar2025-31may2025 01jun2025-31aug2025 01sep2025-30nov2025 \
01dec2025-28feb2026 01mar2026-31may2026"

total=0; done=0; skip=0; fail=0
for tag in $TAGS; do
  total=$((total+1))
  out="$CACHE/${tag}_form13f.zip"
  url="$BASE/${tag}_form13f.zip"
  remote=$(curl -sS -I -A "$UA" --max-time 40 "$url" 2>/dev/null | grep -i '^content-length' | tr -d '\r' | awk '{print $2}')
  if [ -f "$out" ] && [ -n "$remote" ] && [ "$(stat -f%z "$out" 2>/dev/null)" = "$remote" ]; then
    echo "[skip] $tag (已完整 $((remote/1024/1024))MB)"; skip=$((skip+1)); continue
  fi
  echo "[get ] $tag  remote=${remote:-?} ($([ -n "$remote" ] && echo $((remote/1024/1024)) || echo '?')MB)"
  if curl -C - -fL --retry 6 --retry-delay 3 --connect-timeout 30 -A "$UA" -o "$out" "$url" 2>/dev/null; then
    echo "[ok  ] $tag  ->  $(stat -f%z "$out" 2>/dev/null | awk '{printf "%.0fMB", $1/1024/1024}')"
    done=$((done+1))
  else
    echo "[FAIL] $tag (重跑本脚本会续传)"; fail=$((fail+1))
  fi
  sleep 1   # 对 SEC 礼貌限速
done
echo "================ 汇总 ================"
echo "共 $total 季 | 本次新下 $done | 跳过(已完整) $skip | 失败 $fail"
echo "缓存目录: $CACHE  当前总大小: $(du -sh "$CACHE" 2>/dev/null | awk '{print $1}')"
[ "$fail" -eq 0 ] && echo "ALL DONE ✅" || echo "有 $fail 季失败，重跑 download_13f.sh 续传"
