# Qwen4-35B-A3B Routing Prior (`qwen4-35b-a3b-routing-prior.bin`)

- **Format**: Raw `[40][256]uint64` little-endian (`81,920` bytes) storing cumulative expert selection counts across all 40 MoE layers (`256` experts/layer).
- **Shipped SHA-256**: `d508d91e84933e7b1ee827c31c2c4cc8a151dd9af5a048a44bdde7a92a96aea0`
- **Provenance**: Blended from the Session-2 6-domain baseline trace (`v1`, `1,789` tokens) and the Session-4 40-prompt coding/math/reasoning trace (`v2`, `16,492` tokens) using `shipped[i] = v2[i] + 2 * v1[i]` (`82.17%` `v2` / `17.83%` `v1`, `20,070` effective tokens, `121` zero entries).
- **Updating / regenerating**:
  ```bash
  SQUID_ROUTE_TRACE=tools/decode-cache/qwen4-35b-a3b-routing-prior.bin \
  SQUID_ROUTE_TRACE_ACCUM=1 \
  ./zig-out/bin/squid-qwen4 serve <model_dir> ...
  ```
