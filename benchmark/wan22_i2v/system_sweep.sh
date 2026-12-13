#!/usr/bin/env bash
# Run from the wan22-i2v container. Keep every attempt and the exact invocation.
set -euo pipefail
cd /exp
test -f .wan22-results
here=$(cd "$(dirname "$0")" && pwd)
stamp=$(date +%Y%m%dT%H%M%S)
index="audit/system-$stamp.tsv"
mkdir -p audit
exec 8>system-queue.lock
flock -n 8 || exit 2
if [[ -n ${AFTER_RUN:-} ]]; then
  test -d "$AFTER_RUN"
  until test -s "$AFTER_RUN/exit"; do sleep 3; done
  sleep 4
fi
for name in "$@"; do
  args=(--ids i2v-07,i2v-09 --repeat 1)
  case "$name" in
    decode)
      run="/exp/audit/decode-$(date +%Y%m%dT%H%M%S)"
      mkdir "$run"
      input=${LATENT:-/exp/audit/layer-20261213T082154/08-i2v-09.pt}
      test -r "$input"
      rc=0
      flock -n /exp/run.lock torchrun --nnodes=1 --master-addr=127.0.0.1 --master-port=29568 --nproc-per-node=4 \
        "$here/decode_probe.py" "$input" "$run" --repeat 5 >"$run/run.log" 2>&1 || rc=$?
      echo "$rc" > "$run/exit"
      printf '%s\t%s\t%s\n' "$name" "$run" "$rc" >> "$index"
      continue ;;
    leader|t5-layer|transport|snapshot|layer) args=(--ids all --repeat "${ROUNDS:-1}") ;;
    leader-bf16) args=(--ids all --repeat 1 --final-latents) ;;
    leader-whole|graph-t5|graph-whole) ;;
    *) echo "Unknown experiment: $name" >&2; exit 1 ;;
  esac
  rc=0
  bash "$here/run.sh" "$name" "${args[@]}" || rc=$?
  if [[ $rc == 2 ]]; then exit 2; fi
  run=$(cat "audit/$name.latest")
  printf '%s\t%s\t%s\n' "$name" "$run" "$rc" >> "$index"
done
