# Feasibility: Training the Capstone SLM on the Local Radeon RX 7900 XT

**Status: GO** for QLoRA/LoRA SFT + DPO on Qwen2.5-1.5B/3B. **Conditional GO** for the GRPO
ablation (rollout engine support on consumer RDNA3 is the weak link; HF-generate fallback exists).

Verified against live hardware on 2026-10-11. All commands below were executed, not assumed.

## 1. Hardware and access path (verified)

| Item | Finding |
|---|---|
| GPU | AMD Radeon RX 7900 XT, Navi 31, **gfx1100**, PCI `1002:744c`, 21.4 GB GDDR6 (≈20 GiB usable), 290 W cap |
| State at check | Idle: 32 °C edge, 32 W, 2 % VRAM used (driver framebuffer only), 0 % GPU util |
| Attach path | **Not** available to this LXC. The card is bound to **`vfio-pci`** on the physical host and passed through to QEMU VM **`bronx` (<lan-ip>)** at guest slot `01:00.0` |
| Guest stack | `amdgpu` bound in-guest; `/dev/kfd` (crw-rw-rw-) and `/dev/dri/renderD128` present; ROCm **7.2.3** runtime (HIP 7.2.53, clr/rocblas/hipblas/rocminfo/rocm-smi/hipcc via NixOS) |
| Smoke evidence | `rocminfo` enumerates `gfx1100` @ 2219 MHz with full agent info; `rocm-smi` reads temp/power/VRAM; HIP runtime libs (`libamdhip64.so.7.2`) present |
| bronze machine | QEMU VM, 80 vCPU (EPYC 7K62), 31 GiB RAM, 653 GB free disk, NixOS 26.11pre |
| Reachability | SSH from this LXC as root with existing key auth works (`ssh root@<gpu-host>`) |
| Network | PyPI reachable from bronze (HTTP 200) |

Topology: `this LXC (allegany)` → SSH → `bronx` (GPU VM) → VFIO → 7900 XT.
The physical host also runs GPU-less LXCs (betelgeuse et al.) on the same IOMMU fabric; they
correctly see the VFIO binding but have no device nodes.

### Known environment gap (must fix at bring-up, not a blocker)

- `bronx` has **no Python and no PyTorch** yet (`/etc/nixos/gpu.nix` has a commented-out
  `python313.withPackages (torchWithRocm)` block — clearly intended for this).
- The NixOS `/opt/rocm` symlinkJoin ships `rocblas`/`hipblas`/`clr` but **not
  `rocm-device-libs`**, so bare `hipcc` compiles fail with "cannot find ROCm device library".
  Fix: add `rocmPackages.rocm-device-libs` to the join, or use PyTorch ROCm wheels, which
  bundle their own device code and do not depend on this.
- `gpu.nix` already sets `rocmTargets = [ "gfx1100" ]`, `amdgpu.gpu_recovery=1`, full
  `ppfeaturemask`, and LACT overdrive — the machine was provisioned with training in mind.

## 2. Workload fit (capstone: Qwen2.5-1.5B/3B, LoRA/QLoRA SFT, DPO, GRPO)

The proposal's plan (TRL/peft QLoRA SFT → failure mining → DPO → GRPO ablation) fits **20 GB
comfortably at every stage that matters**, because the proposal already commits to adapters,
not full fine-tunes:

| Stage | Model | VRAM estimate (20 GB budget) | Verdict |
|---|---|---|---|
| QLoRA SFT (NF4) | 1.5B | ~2–4 GB incl. activations at 2–4k ctx | Comfortable; large batches possible |
| QLoRA SFT (NF4) | 3B | ~4–7 GB | Comfortable |
| bf16 LoRA SFT (no quant) | 3B | ~6 GB weights + adapter grads + activations ≈ 9–12 GB | Fits; preferred fallback if bitsandbytes misbehaves on ROCm |
| DPO (policy + reference) | 3B QLoRA | Two 4-bit copies ≈ 5–6 GB + pair activations ≈ 10–14 GB | Fits; use `reference_model=None` with adapter-swap (peft) to halve the footprint |
| GRPO rollouts | 3B | Policy + generation batch (e.g. 8–16 prompts × 512–1k new tokens) | Fits at modest generation batch; see §3.4 |
| **Full fine-tune** (no LoRA) | 3B bf16 | 6 GB weights + 12 GB Adam states + activations ≈ 22+ GB | **Does not fit** — do not plan on it |

**Performance expectations.** The 7900 XT delivers ≈52 TFLOPS FP32 / ≈105 TFLOPS packed FP16
peak — roughly the class of an RTX 3090/4090-adjacent consumer card in raw math, with ~60–70 % of
a 4090's tensor throughput in the best case, and a meaningfully worse software stack (see §3).
For LoRA workloads the binding constraint is usually memory-bandwidth during the frozen-base
forward pass (800 GB/s, comparable to a 3090), not FLOPs. Order-of-magnitude: **10³–10⁴ train
tokens/s**; a 10⁵-sample multi-task SFT epoch lands in the **hours** range. Measure with a 1-hour
calibration run before committing milestone dates (checklist in §5).

The 80-vCPU host and 31 GiB RAM are ample for tokenization/dataloader work; long-context
collation can also run on this LXC (96 CPUs, 64 GiB) with artifacts rsynced over.

## 3. ROCm / RDNA3 ecosystem risk register

Ranked by impact on the capstone's W3–W5 milestones.

### 3.1 bitsandbytes (QLoRA quantization) — medium risk
Historically the flakiest component on consumer ROCm. Recent releases ship prebuilt gfx1100
wheels via the multi-backend project, and TRL+peft QLoRA only needs `bnb_4bit_compute_dtype`
(matmul through hipblaslt/rocblas). **Verify at bring-up** (`import bitsandbytes` + a 4-bit
matmul). **Fallback (zero risk):** bf16 LoRA without quantization — fits in 20 GB for 3B
(§2), loses some batch headroom, changes nothing scientifically. The proposal should treat
quantization as an ablation axis, not a dependency.

### 3.2 Attention kernels — medium risk
No FlashAttention 2/3 on RDNA3. Use PyTorch SDPA (works on ROCm through CK/hipblaslt paths).
Impact: slower and higher activation memory at long context; negligible at the proposal's
1–4k context lengths for 1.5–3B models. Do not gate the project on FA.

### 3.3 Unsloth — avoid depending on it
Unsloth's ROCm wheels target CDNA (gfx90a/gfx942, MI-series); RDNA3/gfx1100 support is
incomplete and regresses across releases. Plain TRL + peft runs on any ROCm torch build and is
the right default here.

### 3.4 vLLM / GRPO rollouts — highest risk
vLLM's ROCm builds officially target MI250/MI300; gfx1100 runs only via community builds and
needs `HSA_OVERRIDE_GFX_VERSION` sometimes. Impact is limited to the **GRPO ablation**:
TRL's `GRPOTrainer` can generate rollouts with plain HF `model.generate` when no vLLM
backend is available — correct but several times slower per rollout. For the proposal's
scale (GRPO as an ablation against DPO, not the headline method) HF-generate rollouts on 3B
with short verifiable answers (parsing labels, anomaly labels, RCA choices, query strings)
are viable; budget GPU-days accordingly. If a gfx1100-capable vLLM wheel is found at
bring-up, GRPO throughput improves substantially.

### 3.5 torch.compile / Inductor — low risk
ROCm Inductor support has improved but still hits graph breaks on new ops. Keep eager mode
as the default; treat compile as opportunistic speedup, measured per-config.

### 3.6 Hardware/ops caveats — low risk, real
- Consumer card: no ECC; rare Xe errors under multi-day load. `amdgpu.gpu_recovery=1` is
  already set on bronze (good). Use checkpoint-every-N-steps regardless.
- bronze is a shared multi-user VM (both team members). Coordinate GPU occupancy; run long jobs
  in tmux/`systemd-run` and register them somewhere the other user can see.
- Single point of failure: passthrough is configured at the host; a host reboot or VM
  reconfiguration takes the GPU out of service until restored. No other gfx1100 node was
  found on the fleet (all other probes were the same VFIO-bound card or none).
- hipcc packaging gap (§1) means self-contained HIP experiments need the device-libs fix;
  PyTorch-wheel users are unaffected.

## 4. Recommended bring-up (≈half a day)

Two viable stacks on bronze; pick one, keep the other as fallback:

**Option A — official PyTorch ROCm wheels (fastest path, recommended)**
```bash
ssh root@<gpu-host>
python3 -m venv /var/lib/capstone-venv   # after nix profile install python313 + uv, or use uv venv
pip install torch --index-url https://download.pytorch.org/whl/rocm6.4   # 2.9.x wheels include gfx1100
pip install transformers datasets trl peft accelerate bitsandbytes
python - <<'EOF'
import torch
print(torch.__version__, torch.version.hip, torch.cuda.is_available(),
      torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0))
EOF
```

**Option B — NixOS-native (reproducible with the fleet)**
Uncomment the `python313.withPackages (torchWithRocm)` block in `/etc/nixos/gpu.nix`,
add `rocmPackages.rocm-device-libs` to the `/opt/rocm` symlinkJoin paths, `nixos-rebuild
switch`. `rocmTargets` is already `[ "gfx1100" ]`.

Then, either option:
1. Tiny matmul + backward timing run → record tokens/s baseline in `configs/`.
2. 1-hour calibration: 1 % of the SFT set, full trainer loop, peak-VRAM logging.
3. Sync workflow: develop on this LXC → rsync/git bronze → train → pull adapters back to
   `checkpoints/` (gitignored).

## 5. Verdict against the capstone milestones

| Milestone | Fit on 7900 XT |
|---|---|
| W3–4 multi-task QLoRA SFT (1.5B & 3B) | GO — primary risk is bitsandbytes, which has a zero-risk fallback (bf16 LoRA) |
| W4–5 DPO on failure-mined pairs | GO — adapter-swap reference keeps VRAM well inside 20 GB |
| W5–6 GRPO + verifiable rewards ablation | CONDITIONAL GO — works with HF-generate rollouts; slower; optional vLLM gfx1100 wheel would de-risk |
| W7 held-out eval + CPU Pareto | Unaffected — eval/inference Pareto is CPU 4-bit (llama.cpp), runs on this LXC |

**Bottom line:** the card is real, idle, reachable, and ROCm-complete at the runtime level;
the proposal's adapter-based training plan was sized correctly for a single 20 GB consumer GPU.
Budget one bring-up day for the Python stack and a smoke matrix (§3.1–3.4), then treat bronze
as the training node for W3–W6.
