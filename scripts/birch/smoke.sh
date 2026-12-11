#!/usr/bin/env bash
# GPU smoke test on birch: device visible, bf16 matmul, SDPA, bitsandbytes 4-bit if installed.
# Needs the GPU mostly free (close games; the desktop itself is fine).
#
#   bash scripts/birch/smoke.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
PY="${PY:-.venv/bin/python}"
"$PY" - <<'PY'
import time, torch
assert torch.cuda.is_available(), "torch sees no ROCm device"
p = torch.cuda.get_device_properties(0)
free, total = torch.cuda.mem_get_info()
print(f"device {p.name} {getattr(p, 'gcnArchName', '?')}  vram free {free/2**30:.1f} / {total/2**30:.1f} GiB")
a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
b = torch.randn_like(a)
torch.cuda.synchronize(); t = time.time()
for _ in range(20): c = a @ b
torch.cuda.synchronize(); dt = time.time() - t
print(f"bf16 matmul {20 * 2 * 8192**3 / dt / 1e12:.1f} TFLOPS")
q = torch.randn(4, 16, 2048, 128, device="cuda", dtype=torch.bfloat16)
o = torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
print("sdpa ok", tuple(o.shape))
try:
    import bitsandbytes as bnb
    lin = bnb.nn.Linear4bit(1024, 1024, compute_dtype=torch.bfloat16, quant_type="nf4").cuda()
    print("bitsandbytes 4-bit ok", lin(torch.randn(2, 1024, device="cuda", dtype=torch.bfloat16)).shape)
except Exception as e:  # QLoRA is optional; bf16 LoRA fits for 3B
    print("bitsandbytes unavailable:", type(e).__name__, str(e)[:200])
PY
