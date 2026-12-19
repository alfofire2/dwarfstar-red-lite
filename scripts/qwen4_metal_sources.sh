# dev86 stage 3b: sources, flags and libraries of everything that links the Qwen4 Metal backend (sourced by
# build_qwen4.sh, build_qwen4_metal.sh and sanitize_offline.sh; needs ROOT). The backend reuses the persistent
# engine's kernel library and its expert cache, so it links the engine's sources without a main().
N="$ROOT/native"
QWEN4_METAL_SOURCES=(
  "$N/redlite_native_qwen4.c" "$N/redmetal_qwen4.m"
  "$N/redlite_native_engine.c" "$N/redlite_native_engine_cpu.c" "$N/redlite_native_tokenizer.c"
  "$N/redlite_native_gguf_dir.c" "$N/redlite_native_quant_cpu.c" "$N/redlite_native_iq3.c" "$N/redlite_native_layer_map.c"
  "$N/redlite_native_router.c" "$N/redlite_native_router_exec.c" "$N/redlite_native_shared_exec.c" "$N/redlite_native_iq2_xxs.c"
  "$N/redlite_native_gguf.c" "$N/redlite_native_cache.c" "$N/redlite_native_model.c" "$N/redlite_native_tables.c"
  "$N/redlite_native_reference.c" "$N/redlite_native_metal.c" "$N/redlite_native_statecache.c"
  "$N/redmetal_topk.m" "$N/redmetal_router.m" "$N/redmetal_engine.m" "$N/redmetal_engine_prefill.m"
)
QWEN4_METAL_FLAGS=(-O3 -std=c11 -D_FILE_OFFSET_BITS=64 -D_POSIX_C_SOURCE=200809L -DRL_QWEN4_METAL=1
  -Wall -Wextra -Wpedantic -Wno-overlength-strings -Wno-gnu-conditional-omitted-operand -Wno-nullability-extension
  -fobjc-arc -I"$N")
QWEN4_METAL_LIBS=(-framework Foundation -framework Metal -framework MetalPerformanceShaders -lm -lpthread)
