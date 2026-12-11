#!/usr/bin/env bash
# End-to-end measurement: variant(s) x seeds with `10_e2e_eval.py --fast --gen-seed S` (T=0.7),
# one at a time, then the LLM judge (13_judge.py) with 1 repetition.
# Up to 6 network checks 1 min apart before each run. Every run resumes from the cache.
# Usage (from proxy_corpus/analysis): bash 20_run_variant.sh "e3_focus" "1 2"
set -u
VARIANTS=${1:?variantes}; SEEDS=${2:-"1 2"}
PY="${PYTHON:-python}"
export HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf8
LOG=out/e2e/logs; mkdir -p "$LOG"
for i in 1 2 3 4 5 6; do
  code=$(curl -s -o /dev/null -w "%{http_code}" --max-time 20 https://openrouter.ai/api/v1/models)
  echo "comprobación $i: $code $(date +%T)"
  [ "$code" = "200" ] && break
  [ "$i" = 6 ] && { echo "openrouter.ai no responde tras 6 comprobaciones; salgo"; exit 1; }
  sleep 60
done
done_list=""
for s in $SEEDS; do
  for v in $VARIANTS; do
    echo "== $v seed $s $(date +%T)"
    "$PY" -W ignore 10_e2e_eval.py --variant "$v" --gen-seed "$s" --fast > "$LOG/gen_${v}_s$s.log" 2>&1 \
      || { echo "falló $v s$s (ver $LOG/gen_${v}_s$s.log)"; exit 1; }
    grep "^\[[0-9]" "$LOG/gen_${v}_s$s.log" | tail -1
    done_list="$done_list ${v}_s$s"
  done
done
"$PY" -W ignore 13_judge.py $done_list --reps 1 --workers 4 > "$LOG/judge_$(echo $VARIANTS | tr ' ' '_').log" 2>&1
cat "$LOG/judge_$(echo $VARIANTS | tr ' ' '_').log"
echo "FIN $(date +%T)"
