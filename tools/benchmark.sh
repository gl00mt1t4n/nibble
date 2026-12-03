#!/usr/bin/env bash
# nibble vs llama.cpp on the same GGUF, prompt, decode length, and thread counts.
#
#   tools/benchmark.sh [THREADS...]          default: 1 4 6 8 12 14
#
#   NIBBLE_MODEL  Q4_0 GGUF
#   LLAMA_BENCH   llama-bench binary (a Release build; distro builds may have asserts on)
#
# The prompt is the 56-token fixture. llama.cpp is run twice: as shipped (OpenMP passive
# wait) and with OMP_WAIT_POLICY=active, which is its faster setting on this machine.
set -euo pipefail
cd "$(dirname "$0")/.."

Q=${NIBBLE_MODEL:-$HOME/models/tinyllama-1.1b-chat-v1.0-fe8a4ea.Q4_0.pure.gguf}
LLAMA_BENCH=${LLAMA_BENCH:-build/third_party/llama.cpp/build/bin/llama-bench}
THREADS=("${@:-1 4 6 8 12 14}")
read -r -a THREADS <<< "${THREADS[*]}"
DECODE=64
REPEAT=3
PROMPT_TOKENS=$(./build/nibble-cli benchmark "$Q" --prompt-file tests/data/prompts.txt --decode-tokens 1 --repeat 1 \
                  --threads 4 2>/dev/null | sed -E 's/.*"prompt_tokens":([0-9]+).*/\1/')

echo "model $(basename "$Q"), prompt $PROMPT_TOKENS tokens, decode $DECODE tokens, median of $REPEAT"
echo "cpu governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo ?)," \
     "platform profile $(cat /sys/firmware/acpi/platform_profile 2>/dev/null || echo ?)"
echo
echo "| threads | nibble prefill | nibble decode | llama.cpp pp | llama.cpp tg | llama.cpp tg (OMP active) |"
echo "|---:|---:|---:|---:|---:|---:|"
for t in "${THREADS[@]}"; do
  n=$(./build/nibble-cli benchmark "$Q" --prompt-file tests/data/prompts.txt --decode-tokens $DECODE \
        --repeat $REPEAT --threads "$t" 2>/dev/null)
  np=$(sed -E 's/.*"prefill_tok_s":([0-9.]+).*/\1/' <<< "$n")
  nd=$(sed -E 's/.*"decode_tok_s":([0-9.]+).*/\1/' <<< "$n")
  l=$("$LLAMA_BENCH" -m "$Q" -p "$PROMPT_TOKENS" -n $DECODE -r $REPEAT -t "$t" -o csv 2>/dev/null | tr -d '"')
  lp=$(grep -E ",$PROMPT_TOKENS,0,0," <<< "$l" | awk -F, '{print $(NF-1)}')
  lt=$(grep -E ",0,$DECODE,0," <<< "$l" | awk -F, '{print $(NF-1)}')
  la=$(OMP_WAIT_POLICY=active "$LLAMA_BENCH" -m "$Q" -p 0 -n $DECODE -r $REPEAT -t "$t" -o csv 2>/dev/null |
        tr -d '"' | grep -E ",0,$DECODE,0," | awk -F, '{print $(NF-1)}')
  printf "| %s | %.1f | %.1f | %.1f | %.1f | %.1f |\n" "$t" "$np" "$nd" "$lp" "$lt" "$la"
done
