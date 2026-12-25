# dev88: long words in the BPE tokenizer

`bpe_word()` in `native/redlite_native_tokenizer.c`, the only tokenizer (Qwen3-Next and Qwen4 tools and servers),
rescanned every adjacent pair of a word for each merge. That is quadratic in the length of one pre-tokenized word, and
a request with one very long word held a server's only worker for minutes.

## What changed

The scan loop is untouched and still merges short words. A word of `heap_min` symbols or more (default 64; a symbol is
one character of the byte-encoded word, so one input byte) is merged by `merge_heap()` in O(n log n). The environment
variable `RL_TOK_HEAP_MIN` (a positive integer, read when the tokenizer is created) is the A/B switch: 2 sends every
word to the heap, a huge value sends every word to the scan.

## The rule and why the heap gives the same merges

Both loops repeat: among all adjacent pairs (l, r) of live symbols with a merge rank, take the lowest rank and, among
equal ranks, the leftmost; merge r into l; stop when no pair has a rank.

- The heap holds entries (rank, left, length of l, length of r), ordered by (rank, left). Symbols never move in their
  array, so a smaller index is further left.
- Every adjacent pair with a rank is in the heap: all pairs at the start, and after a merge the two new pairs
  (previous, l) and (l, next). No other pair changes.
- A popped entry is used only if l and its current right neighbour still have the recorded lengths. A symbol's length
  only grows, when it absorbs its right neighbour, and becomes 0 when it is absorbed. So an unchanged l still has the
  same neighbour, and an unchanged length means the same text. Anything else is stale and dropped.

So the smallest current entry is the pair the scan would pick. A merged symbol is at most 1023 bytes (`merge_rank()`
refuses longer pairs), so the lengths fit 16 bits.

## Measurements

Apple M4 Max, 48 GiB, 2026-12-25, `redlite-qwen4 tokenize MODEL --file F` on one word of random lower-case letters,
`MODEL` = `Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf` (vocabulary only, CPU). One run each, with other jobs
running on the machine. Wall time of the whole process; peak memory is the "peak memory footprint" of
`/usr/bin/time -l`.

Before (the scan for every word):

| word, bytes | ids | seconds | peak MiB |
| ---: | ---: | ---: | ---: |
| 1,000 | 535 | 0.13 | 40 |
| 20,000 | 10,619 | 2.69 | 41 |
| 100,000 | 52,815 | 102.59 | 44 |
| 200,000 | 105,653 | 663.63 | 47 |
| 1,000,000 | not run | | |

After (default, no variable set):

| word, bytes | ids | seconds | peak MiB |
| ---: | ---: | ---: | ---: |
| 1,000 | 535 | 0.10 | 40 |
| 20,000 | 10,619 | 0.11 | 41 |
| 100,000 | 52,815 | 0.16 | 45 |
| 200,000 | 105,653 | 0.22 | 49 |
| 1,000,000 | 527,434 | 0.74 | 84 |

## What was checked

- `scripts/dev/tokenizer_bpe_check.py MODEL [--qwen4] --big`: heap for every word against scan for every word, same
  ids, on 21 inputs (both tokenizer corpora, random letters, repeated letters and pairs, CJK, accented Latin, runs of
  one character, printable ASCII, a mix). `TOKENIZER BPE CHECK: YES` on the Qwen4 file above and on
  `Qwen_Qwen3-Next-80B-A3B-Instruct-IQ2_XXS.gguf`. The 200,000-letter input runs the heap only. On Qwen3-Next
  `redlite-engine tokenize --text` prints the first 16384 ids, so for the four inputs above that only those and the
  total count are compared.
- Against llama.cpp, with the default and with `RL_TOK_HEAP_MIN=2`: `scripts/dev/qwen4_tokenizer_check.sh` (71 lines
  in three modes, Qwen4) and the three tokenizer checks of `scripts/regress_m4.sh` (`tokenize.chat`,
  `tokenize.vs_llama`, `tokenize.corpus_vs_llama`, Qwen3-Next). All identical.
- Against llama.cpp at the Qwen4 pin, default build: the five words of the table (1,000 to 1,000,000 bytes), identical
  ids. On Qwen3-Next the 1,000 and 20,000 byte words, identical.
- Without a model: `redlite-qwen4 selftest` has two 80-symbol words on its synthetic vocabulary. That vocabulary has no
  chain of merges and no overlapping tie, so it does not test the order of the heap; the checks above do.

Not checked against llama.cpp: long words other than random lower-case letters.

## Scope boundary

- Only the merge loop of one pre-tokenized word changed. The pre-tokenizer and everything per request were and stay
  linear.
- The heap takes up to 36 bytes per symbol of the word (three entries of 12 bytes, allocated at once, mostly never
  touched), on top of the 24 bytes per byte of the word the function already used. Freed with the word.
- Measured on the M4 Max only. Nothing runs on the GPU, and no server was timed.
