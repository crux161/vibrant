# Vibrant HAAR_Q8 Benchmark (M3)

**Device:** Apple M4 Pro (Apple Silicon), MoltenVK 1.4.2 / Vulkan 1.4 loader, headless compute.
**Codec:** `HAAR_Q8` fixed-rate bricks (per-leaf min/scale Q8 → 3D Haar → top-k truncate), 64 B vs 128 B.
**Date:** 2026-12-08. Full per-frame CSVs: `build/bench_openvdb.csv`, `build/bench_ground_explosion.csv`.

## Content
| Source | Frames | License |
|---|---|---|
| OpenVDB `smoke.vdb` (listed as smoke1), `fire.vdb`, `bunny_cloud.vdb` | 1 each | ASFO redistribution; bunny derives from Stanford (research provenance) |
| JangaFX EmberGen **Ground Explosion** | 200 | **CC0 / public domain** |

`testdata/` is gitignored. `smoke1.vdb` is now published as `smoke.vdb` on openvdb.org.

## Methodology
- **Baselines (density channel):**
  - *dense FP32* = active-bbox volume × 4 B.
  - *sparse FP32 VDB* = density grid re-serialized to `.vdb` with OpenVDB default compression.
  - *sparse FP16 NanoVDB* = `createNanoGrid<FloatGrid, Fp16>` buffer size.
- **Compressed size** = activeLeaves × (brickBytes + 8 B per-leaf min/scale). Fixed-rate payload 64/128 B.
- **Error:** CPU decode vs original over all 512 voxels of each active brick; PSNR peak = max density in frame.
- **GPU decode:** wall-clock **min of 5** submit+wait (MoltenVK timestamp queries read 0 on this device), so it
  includes submit/sync overhead — large frames give true throughput, small frames are overhead-floored.
- **Correctness gate:** GPU HAAR decode verified against CPU decode, 512/512 voxels within 2e-3 (maxDiff 4.45e-4).

## OpenVDB samples (per frame)
| File | Active leaves | Sparsity | ×dense FP32 64/128 | ×sparse VDB 64/128 | ×sparse FP16 64/128 | PSNR dB 64/128 | RMSE 64/128 | maxErr 64/128 | GPU ms 64/128 |
|---|---|---|---|---|---|---|---|---|---|
| smoke.vdb | 3,117 | 61.98% | 49.2 / 26.0 | 11.5 / 6.1 | 17.1 / 9.0 | 31.5 / 33.0 | 0.151 / 0.128 | 3.66 / 3.09 | 0.515 / 0.541 |
| fire.vdb | 12,556 | 50.27% | 39.7 / 21.0 | 11.9 / 6.3 | 16.3 / 8.6 | 30.5 / 32.2 | 0.040 / 0.033 | 1.28 / 1.11 | 1.992 / 1.794 |
| bunny_cloud.vdb | 66,212 | 86.71% | 121.3 / 64.2 | 16.0 / 8.5 | 16.5 / 8.8 | 31.6 / 34.2 | 0.073 / 0.054 | 3.36 / 2.80 | 2.113 / 4.167 |

## Ground Explosion (200 frames)
**Byte-weighted aggregate:** mean 4,887 leaves/frame (max 8,901), mean sparsity **74.88%**.
| Baseline | ×64 B | ×128 B |
|---|---|---|
| dense FP32 | **86.7×** | **45.9×** |
| sparse FP32 VDB | **10.5×** | **5.6×** |
| sparse FP16 NanoVDB | **17.1×** | **9.0×** |

**Representative frames** (full per-frame data in the CSV):
| Frame | Leaves | Sparsity | ×dense 64/128 | ×VDB 64/128 | PSNR dB 64/128 | GPU ms 64/128 |
|---|---|---|---|---|---|---|
| 0000 (ignition) | 4 | 87.69% | 12.6 / 6.7 | 37.9 / 20.1 | 23.1 / 23.9 | 0.170 / 0.136 |
| 0010 (early) | 915 | 69.53% | 48.9 / 25.9 | 9.8 / 5.2 | 18.3 / 19.0 | 0.252 / 0.270 |
| 0100 (developed) | 6,628 | 76.61% | 80.3 / 42.5 | 11.4 / 6.0 | 32.7 / 34.1 | 0.954 / 0.966 |
| **0151 (peak)** | **8,901** | **81.18%** | **93.0 / 49.2** | **10.5 / 5.6** | **35.4 / 36.9** | **1.325 / 1.322** |
| 0199 (dissipated) | 0 | — | — | — | empty | 0.000 |

**Peak-frame error (0151):** RMSE 0.00233 / 0.00196, max-abs 0.0650 / 0.0560 (density units).

## GPU decode throughput (this Mac)
| Content | Bricks | ms/frame 64/128 | bricks/ms 64/128 |
|---|---|---|---|
| bunny_cloud (largest) | 66,212 | 2.113 / 4.167 | **~31,300 / ~15,900** |
| Ground Explosion peak | 8,901 | 1.325 / 1.322 | ~6,700 / ~6,700 |
| small frames (<1k bricks) | — | ~0.1–0.5 | overhead-floored (submit+wait) |

At 30 fps the frame budget is 33 ms; even the largest sample decodes in ~2–4 ms, leaving ample headroom.

## Findings & caveats
- **20–100× target:** met vs **dense FP32** (40–121×). Vs **already-sparse FP32 VDB** it is **~10–16× (64 B)** /
  **~5–9× (128 B)** — consistent with DESIGN.md §4.5. Always name the baseline.
- **Sparse FP16 NanoVDB is not always smaller than compressed OpenVDB:** for Ground Explosion the FP16 NanoVDB
  buffer (10.7 MB peak) exceeds the density-only `.vdb` (6.7 MB), because OpenVDB applies block compression +
  tiles while NanoVDB FP16 is uncompressed halves. Vibrant beats both.
- **PSNR is amplitude-dependent:** developed frames hit 30–37 dB, but low-amplitude early frames drop to ~18–23 dB
  at 64 B (fixed-rate Q8 spends bits on a small signal). 128 B adds ~1.5–2 dB. Empty frames are excluded.
  Future: adaptive per-brick budget / Q16 for low-amplitude regions.
- **max-abs error** scales with the content's density range (fire/bunny up to ~3.7 at 64 B); PSNR normalizes it.
- GPU timing is end-to-end submit+wait (min of 5); MoltenVK timestamp queries returned 0, so pure kernel time is
  lower than reported. Throughput figures for large frames are the meaningful ones.
