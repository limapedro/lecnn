# Hardware documentation — RDNA 1–4 + Vulkan

Official sources downloaded locally (see `sources/`, git-ignored binaries;
re-download any time with `fetch_sources.ps1`). Compiled, kernel-design-relevant
summaries live in:

- [`RDNA.md`](RDNA.md) — RDNA 1 / 2 / 3 / 3.5 / 4: waves, dual issue, packed math,
  dot products, WMMA matrix cores per generation, LDS/CU-mode/WGP-mode.
- [`VULKAN.md`](VULKAN.md) — Vulkan compute, subgroups, cooperative matrices,
  FP16/INT8 shader features, and how each maps onto RDNA hardware.
- [`extract_isa_facts.py`](extract_isa_facts.py) / [`extract_sections.py`](extract_sections.py) /
  [`extract_blog.py`](extract_blog.py) — the scanners used to pull the tables below
  out of the PDFs/HTML (requires `pip install pypdf`).

## Source inventory (`sources/`)

| File | What | Pages/size |
|---|---|---|
| `rdna1-isa.pdf` | RDNA 1 ISA Reference Guide (GPUOpen) | 268 pp |
| `rdna1-architecture.pdf` | RDNA architecture presentation (GPUOpen) | 55 pp |
| `rdna2-isa.pdf` | RDNA 2 ISA Reference Guide | 291 pp |
| `rdna3-isa.pdf` | RDNA 3 ISA Reference Guide (Feb 2023) | 609 pp |
| `rdna35-isa.pdf` | RDNA 3.5 ISA Reference Guide | 653 pp |
| `rdna4-isa.pdf` | RDNA 4 ISA Reference Guide (Apr 2025) | 707 pp |
| `amd-rdna-fp16-gemm.html` (+ `.txt` strip) | AMD ROCm blog: FP16 GEMM optimization on RDNA3/4, step-by-step vs hipBLASLt | HTML |
| `vulkan-cooperative-matrices.html` | Khronos tutorial: working with cooperative matrices | HTML |
| `vulkan-coopmatrix-ext.html` | `VK_KHR_cooperative_matrix` extension reference | HTML |
| `glsl-coopmatrix.html` | `GLSL_KHR_cooperative_matrix` ("coopmat") reference | HTML |
| `vulkan-compute-guide.html` | Khronos compute-shader guide | HTML |
| `vulkan-subgroups-guide.html` | Khronos subgroups guide | HTML |

Upstream index pages: AMD ROCm GPU-architecture docs
<https://rocm.docs.amd.com/en/latest/reference/gpu-arch/rdna.html> and GPUOpen
<https://gpuopen.com/amd-gpu-architecture-programming-documentation/>.

## Why this matters for LeCNN

Development GPU: **Radeon RX 7600 (Navi 33, RDNA3, gfx1103-class)**.
Runtime probe (this machine): `shaderFloat16=1 shaderInt8=1 cooperative_matrix=1`.
The tables in `RDNA.md` are the menu of hardware instructions; `VULKAN.md` is which
of them Vulkan can actually reach. Kernel roadmap decisions (tiled FP32 now,
coop-matrix FP16 GEMM next, INT4 via unpack+dot) follow from that intersection.
