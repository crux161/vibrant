# Vibrant — Real-Time Volumetric Compression & Rendering
**Initial design doc · v0.2 · Phase 1 (Ingestion & Layout) + Phase 2 (Compression Codec)**

Apache-2.0. Built on OpenVDB / NanoVDB / **PNanoVDB** (`nanovdb/nanovdb/PNanoVDB.h`, the
pointer-less C99/GLSL/HLSL port, Apache-2.0, tested with Vulkan). Goal: an open replacement
for proprietary volumetric playback tools (e.g. ZibraVDB).

---

## 0. Locked decisions & guardrails

| Decision | Choice |
|---|---|
| Engine / API | **Vulkan + custom C++** host. Compute decode + compute raymarch. |
| Codec strategy | **Hybrid, deterministic-first.** Codec-agnostic packet format so a neural codec plugs in later. |
| Content scale | **1024³ · ~200 frames · 24–30 fps.** Half-res march + temporal upsampling. |
| GPU targets | **Cross-vendor desktop (NV/AMD/Intel) + Apple Silicon (MoltenVK).** Do **not** block a future NVIDIA-only fast path (CUDA interop / BC6H) — keep it behind the codec/decoder abstraction. |

**Guardrail G1 — FP16 handling (portability).** Never depend on `VK_KHR_16bit_storage` in
compute. Pack FP16 pairs into `uint32_t` (`packHalf2x16` / `unpackHalf2x16`) in all
compressed/intermediate SSBOs. Write decoded bricks into a standard **R16F / R8_UNORM 3D
texture atlas** so the half-res raymarch gets **hardware trilinear filtering for free**.
Decode path is `brick_decode.comp → imageStore → atlas` **directly** (R16F / R8_UNORM 3D
storage images are widely supported, including MoltenVK), with a **single compute→shader-
read barrier** — no per-brick `vkCmdCopyBufferToImage` (32k+ copy regions/frame would
bottleneck CPU command recording and MoltenVK). Verify storage-image format support at
bring-up; fall back to RGBA16F packing only if a driver lacks R16F/R8 storage images.

**Guardrail G2 — per-frame active AABB.** Store the tight active **world-space and
index-space bounds** in every frame header. A 1024³ expanding plume may occupy only ~15%
of the domain in early frames; the raymarcher clips rays to this AABB immediately and the
temporal upsampler keeps reprojection bounds tight. (PNanoVDB already carries
`world_bbox[6]` per grid and `bbox_min/max` per root/node — we surface a *tight active*
AABB computed from active leaves, not the full domain.)

**Guardrail G3 — reserve temporal + LOD header fields now.** Every packet/chunk header
carries `frame_type` (keyframe vs delta), `lod_level` (uint8, default 0), and
`channel_mask` (density / temperature / velocity). A few bytes now prevent a v2 format
break later.

**Portable feature floor.** Vulkan 1.2 core (1.3 optional). Storage buffers + 3D textures +
`packHalf2x16`. **No** mandatory subgroup ops, **no** mandatory buffer-device-address
(PNanoVDB is offset-based anyway), **no** 16-bit SSBO access, **no** geometry/tessellation.
Any optional fast path (subgroup wavefront decode, BDA, BC6H, CUDA) is feature-gated.

---

## 1. Architecture overview

```
                 OFFLINE (C++ / OpenVDB)                         RUNTIME (Vulkan)
 ┌───────────────────────────────────────────┐   ┌──────────────────────────────────────────────┐
 │ .vdb sequence (density/temp/velocity)     │   │  Streamer (Phase 3)                          │
 │   │ openvdb::io::File                     │   │   disk/RAM .vbr ──► compressed ring (SSBO)   │
 │   ▼                                       │   │        │ transfer queue + fences             │
 │ Phase 1: build PNanoVDB topology,         │   │        ▼                                     │
 │          enumerate active leaves,         │──►│  Phase 2: GPU brick decoder (compute)        │
 │          quantize per-leaf (min/max)      │   │   compressed brick ──► imageStore ──► atlas  │
 │   ▼                                       │   │        ▼                                     │
 │ Phase 2 encoder: Haar wavelet + truncate, │   │  Decoded brick atlas (R16F/R8 3D texture)    │
 │          fixed-rate brick payloads        │   │        │                                     │
 │   ▼                                       │   │        ▼                                     │
 │ .vbr container (frames + packets)         │   │  Phase 4: HDDA raymarch (PNanoVDB traversal) │
 └───────────────────────────────────────────┘   │   + low-res transmittance + temporal reproj  │
                                                  └──────────────────────────────────────────────┘
```

**Key structural principle: separate *topology* from *values*.**
- **Topology** = PNanoVDB root/upper/lower tree + leaf headers (bbox + value_mask). Small,
  changes slowly across frames → cached / delta-updated. Drives HDDA empty-space skipping.
- **Values** = compressed brick payloads in the packet; decoded on demand into a **brick
  atlas ring buffer**. A per-leaf `brickSlot` indirection redirects PNanoVDB's leaf value
  fetch to the atlas. This is what makes streaming + on-the-fly decode possible.

**Bring-up shortcut (Phase 1a):** first decode to a *standard inline FP16 NanoVDB buffer*
and run PNanoVDB **unmodified** to validate traversal/render. Then (Phase 1b/2) switch leaf
values to brick-indirection for streaming. The topology code is identical in both.

---

## 2. Coordinate system & tree (grounded in PNanoVDB)

Index space `[0,1024)³`. Verified PNanoVDB constants:

| Level | Voxel extent | Children | `TABLE_COUNT` | `BASE_SIZE` | Notes |
|---|---|---|---|---|---|
| Leaf  | 8³ = 512 vox | — | 512 | 80 B | bbox 16B + value_mask 64B, then min/max + values |
| Lower | 128³ | 16³ = 4096 leaves | 4096 | 1056 B | value_mask + child_mask 512B each, then child table |
| Upper | 4096³ | 32³ = 32768 lowers | 32768 | 8224 B | value_mask + child_mask 4096B each, then child table |
| Root  | tiles of 4096³ | hash/dense tile map | — | — | tile = upper node or constant/background |

For a **1024³ domain**: 1 upper node, ≤ (1024/128)³ = **512 lower nodes**, ≤ (1024/8)³ =
**2,097,152 leaves** (only the sparse active subset is stored). Wide internal nodes give
HDDA large (128³) empty-space skips.

Node field offsets (from PNanoVDB.h, used verbatim):
- Leaf: `BBOX_MIN 0`, `BBOX_DIF_AND_FLAGS 12`, `VALUE_MASK 16`; value table has negative
  offsets `MINIMUM 16`, `QUANTUM 12` (i.e. **per-leaf min + scale already exist** for
  quantized codecs — our Q8/Q16 reuses this convention).
- Lower: `VALUE_MASK 32`, `CHILD_MASK 544`, child table after `BASE_SIZE 1056`.
- Upper: `VALUE_MASK 32`, `CHILD_MASK 4128`, child table after `BASE_SIZE 8224`.
- Grid flags `HAS_BBOX (1<<1)`, `HAS_MIN_MAX (1<<2)`; grid `world_bbox[6]` @560.
- Built-in grid codecs: `FP4=13, FP8=14, FP16=15, FPN=16`. We add Vibrant brick codecs
  (§4.1) alongside these.

---

## 3. Phase 1 — Ingestion & Layout

### 3.1 Host ingest pipeline (offline, C++ / OpenVDB)
1. `openvdb::io::File` → read `density` (FloatGrid), `temperature` (FloatGrid),
   `velocity` (Vec3fGrid, often staggered/MAC). Apply grid→world transform; resample/clip
   to the 1024³ domain.
2. Build NanoVDB topology (`nanovdb::tools::createNanoVDB` / `OpenToNanoVDB.h`). Enumerate
   active leaves; compute the **union occupancy** across channels (one shared topology).
3. Compute **tight active AABB** (G2) from active leaf bboxes, in index + world space.
4. Per active leaf, per channel: compute `min`/`max` over active voxels → choose codec
   (§4.1) under an error budget → quantize. Velocity defaults to higher precision (Q16/FP16).
5. Emit topology blob + leaf descriptors + quant params; hand payloads to the Phase-2 encoder.
6. Write `.vbr` container (§3.4). Parallelize over leaves (TBB / std::thread).

### 3.2 GPU data structures

**FrameHeader** (SSBO, fixed size, G2 + G3 fields reserved):
```glsl
struct FrameHeader {              // 128 bytes, 16B-aligned
    uint  magic;                  // 'VBR1'
    uint  version;                // major<<21 | minor<<10 | patch (PNanoVDB convention)
    uint  frameIndex;
    uint  frameType;              // G3: 0=keyframe, 1=delta
    uint  lodLevel;               // G3: uint8 in low byte, default 0
    uint  channelMask;            // G3: bit0 density, bit1 temperature, bit2 velocity
    uint  codecId;                // default brick codec for this frame (§4.1)
    uint  brickBytes;             // fixed payload size for codecId (0 => use offset table)
    uvec2 activeLeafCount;        // per-channel counts packed, or see channel tables
    ivec3 indexBBoxMin;           // G2: tight active bounds, index space
    ivec3 indexBBoxMax;
    vec3  worldBBoxMin;           // G2: tight active bounds, world space
    vec3  worldBBoxMax;
    uint  topologyOffset;         // byte offset of PNanoVDB topology blob in packet
    uint  leafDescOffset;         // byte offset of LeafDesc table
    uint  brickOffsetOffset;      // byte offset of brick payload offset table
    uint  payloadOffset;          // byte offset of compressed payload block
    uint  quantParamOffset;       // byte offset of per-leaf quant params (if not in leaf)
    uint  prevFrameHeaderOffset;  // for delta frames (frameType=1)
    uint  _reserved[4];           // G3: room for temporal/LOD/codec growth, zero-filled
};
```

**LeafDesc** (our brick-indirection layer; one per active leaf, indexed by leaf ordinal):
```glsl
struct LeafDesc {                 // 32 bytes
    uint  brickSlot;              // index into decoded atlas ring; 0xFFFFFFFF = not resident
    uint  payloadOffset;          // byte offset of this brick's payload (redundant w/ table, cache)
    uint  codecFlags;             // codecId(8) | quantType(8) | channelCount(8) | flags(8)
    uint  subOccupancy;           // 8 bits: which 4³ sub-cells of the 8³ brick are non-empty
    vec4  quantMin;               // per-channel dequant min  (FP32; see note)
    vec4  quantScale;             // per-channel dequant scale (max-min)/levels
};
```
> Precision note: `quantMin/Scale` are FP32 here (48–64B leaf) to avoid half-precision
> banding on wide-range density. A 32B variant packs them as `packHalf2x16` (G1) when the
> per-leaf range is narrow; choose per channel. `subOccupancy` accelerates intra-leaf HDDA.

**Topology blob** = PNanoVDB root/upper/lower nodes + leaf headers **verbatim** (§2). Leaf
*value arrays are omitted*; values are resolved via `LeafDesc.brickSlot → atlas`. PNanoVDB
traversal (root→upper→lower→leaf, masks, bbox, HDDA) is reused unchanged; only the leaf
value fetch is wrapped:
```glsl
float vibrant_leafValue(LeafDesc ld, vec3 p, int channel) {
    // p = continuous brick-local position in [0,8). M1: 8³ bricks, NO apron.
    // Clamp to outermost texel centers so hardware trilinear never bleeds across
    // the brick boundary into a neighboring atlas slot:
    vec3 uvwBrick = clamp(p / 8.0, vec3(0.5 / 8.0), vec3(7.5 / 8.0));
    vec3 uvw = atlasUVW(ld.brickSlot, uvwBrick);
    return texture(atlas[channel], uvw).r;   // dequant already applied at decode time
}
```

### 3.3 Memory layout (per frame packet, byte-level)
```
offset 0                 FrameHeader            (128 B)
+128                     TopologyBlob           (PNanoVDB root/upper/lower + leaf headers)
+topologyOffset          ─ root tile map
                         ─ upper node(s)        (~136 KB for 1024³)
                         ─ lower nodes          (~17 KB each, ≤512)
                         ─ leaf headers         (80 B × activeLeaves)
+leafDescOffset          LeafDesc[]             (32–64 B × activeLeaves)
+brickOffsetOffset       uint brickOffset[]     (4 B × activeLeaves × channels)
+quantParamOffset        (optional float min/scale pairs if not in LeafDesc)
+payloadOffset           PayloadBlock           (compressed brick bytes, §4)
```
Topology is the bulk of the *non-value* data but is small vs values and **temporally
coherent** → Phase 3 caches it and delta-updates only changed nodes on `frameType=1`.

### 3.4 Container / packet file format (`.vbr`)
```
ContainerHeader { magic 'VBR1', version, frameCount, fps, domainDim, channelMask,
                  frameTableOffset, codecRegistryOffset, _reserved[] }
FrameTable[frameCount] { uint64 packetOffset, uint64 packetBytes, uint frameType,
                         uint lodLevel, ivec3 indexBBoxMin/Max, uint64 topologyHash }
CodecRegistry[] { codecId, name, brickBytes, decodeShaderHash }   // hybrid plug-in point
FramePacket[frames]  (each = §3.3 layout)
```
`topologyHash` lets the streamer reuse a cached topology across frames. `CodecRegistry`
is the hybrid abstraction: the runtime picks a decoder shader by `codecId`.

### 3.5 Phase 1 dispatch flow
Offline (CPU): ingest → topology → quantize → encode → write. No GPU dispatch in Phase 1
except the bring-up upload:
| Step | Op | Queue | Notes |
|---|---|---|---|
| 1 | `vkCmdCopyBuffer` staging→topology SSBO | transfer | per-frame or cached |
| 2 | `vkCmdCopyBuffer` staging→LeafDesc SSBO | transfer | |
| 3 | barrier: transfer→compute/fragment read | — | `VK_ACCESS_SHADER_READ` |
| 4 (bring-up) | decode inline FP16 → PNanoVDB buffer | compute | Phase 1a only |

---

## 4. Phase 2 — Compression Codec (deterministic-first, hybrid)

### 4.1 Codec registry (codec-agnostic)
| codecId | Name | Payload | GPU decode cost | Use |
|---|---|---|---|---|
| 0 | `RAW_FP16` | 512×FP16 = 1024 B/brick | trivial | bring-up / quality ref |
| 1 | `Q8` | 512×u8 = 512 B/brick | dequant only | density (narrow range) |
| 2 | `Q16` | 512×u16 = 1024 B/brick | dequant only | velocity / temp |
| 3 | `HAAR_Q8` (default) | fixed ~64–128 B/brick | inverse 3D Haar + dequant | density/temp |
| 4 | `HAAR_Q16` | fixed ~128–256 B/brick | inverse Haar + dequant | velocity |
| 5+ | `NEURAL_HASH` (reserved) | weight blob | MLP/hash eval or bake | future neural |

Per-frame `codecId` + per-leaf `codecFlags` allow mixing. `brickOffset[]` gives O(1) random
access regardless of variable payload size (no prefix-sum needed).

### 4.2 Deterministic brick codec (`HAAR_Q8`, default)
Per 8³ brick (512 voxels), per channel:
1. **Quantize** with per-leaf `min`/`scale` (NanoVDB leaf minimum/quantum convention):
   `q = round((v - min)/scale)`, `scale=(max-min)/255` (Q8) or `/65535` (Q16).
2. **3D Haar wavelet** (8³ → 512 coefficients, 3 levels). Energy compacts into low-frequency
   coeffs; smooth smoke/fire truncates well.
3. **Truncate + fixed-rate pack**: keep top-`k` coefficients by magnitude into a fixed
   `brickBytes` budget; store `(positionIndex:u16, value:i16)` pairs; zero-pad remainder.
   Missing coefficients = 0 on decode. Fixed rate ⇒ predictable decode cost + easy streaming.
4. Empty bricks (all background) are **not stored** (topology child_mask already drops them).

Payload layout (fixed `brickBytes`):
```
u16 numCoeffs; u16 flags;
struct { u16 pos; i16 val; } coeffs[numCoeffs];   // pos: coeff index 0..511; val: fixed-point x8
u8  _pad[brickBytes - 4 - 4*numCoeffs];
```
> Fixed-rate trades a little ratio for O(1) access + uniform decode cost. A variable-rate
> mode (better ratio) is possible later via the same `brickOffset[]` table.

### 4.3 Offline encoder pipeline (CPU)
`for each active leaf, channel:` quantize → Haar → truncate → pack → append to PayloadBlock,
record `brickOffset[]`. Parallel over leaves. Emit per-leaf `quantMin/Scale` into LeafDesc.
Deterministic, no training, reproducible bit-for-bit (important for delta frames + caching).

### 4.4 GPU compute decoder (dispatch flow)
Input: compressed ring SSBO + `brickOffset[]` + LeafDesc + a **decode request list** (brick
IDs to make resident, produced by Phase-3 visibility/prefetch). Output: **`imageStore`
directly into the R16F/R8 3D atlas** at each brick's slot — no staging buffer, no per-brick
copy. A single compute→shader-read barrier makes the atlas visible to the marcher.

| Pass | Shader | Dispatch | Work |
|---|---|---|---|
| D0 | `decode_indirect_setup` | 1 group | build `VkDispatchIndirect` args from request count (or CPU fills) |
| D1 | `brick_decode.comp` | **indirect**, `ceil(N/BRICKS_PER_GROUP)` groups | 1 workgroup (64–128 threads) per brick: read payload → inverse Haar → dequant → `imageStore(atlas, slotCoord, v)` |
| D2 | barrier | — | `VK_ACCESS_SHADER_WRITE → VK_ACCESS_SHADER_READ`, image layout `GENERAL → SHADER_READ_ONLY_OPTIMAL` |

`brick_decode.comp` sketch (G1: no 16-bit SSBO; atlas write is `imageStore`, driver converts
float→R16F):
```glsl
layout(local_size_x=64) in;
layout(r16f, binding=0) uniform image3D atlas;   // R8_UNORM variant: layout(r8, ...)
// each workgroup decodes one brick; 512 voxels / 64 threads = 8 voxels/thread
uint brickId = requestList[gl_WorkGroupID.x];
uint off     = brickOffset[brickId];
// 1) load coeffs, 2) inverse 3D Haar into shared float[512],
// 3) v = min + q*scale, 4) imageStore(atlas, slotBase + ivec3(i), vec4(v,0,0,0))
```

**Atlas filtering / brick-boundary bleed (M1 decision).** With 8³ bricks packed edge-to-edge
in the atlas, hardware trilinear at a brick edge interpolates into the *neighboring slot*
(bleed). For M1 bring-up we **clamp brick-local UVs to [0.5/8, 7.5/8]** (outermost texel
centers, §3.2) so filtering never crosses a slot boundary — zero bleed, at the cost of half a
texel of edge interpolation. **TODO:** once we see real smoke, evaluate a **1-voxel apron**
(9³ one-sided or 10³ full slots) to restore correct edge filtering; revisit the atlas budget
(§6) then. Do not add the apron preemptively.

### 4.5 Compression ratio budgets (honest baselines)
Assume 1024³, ~5% active ⇒ ~100k leaves/frame; 5 scalar fields (dens, temp, vx, vy, vz).

| Representation | Bytes/frame | Ratio vs dense FP32 |
|---|---|---|
| Dense FP32 (baseline) | ~21.5 GB | 1× |
| Sparse FP32 VDB (~100k leaves) | ~1.0 GB | ~21× |
| Sparse FP16 | ~0.5 GB | ~43× |
| **Vibrant HAAR_Q8/Q16 (~48 MB/frame)** | **~32–64 MB** | **~350–670×** |

**Reading the 20–100× target:** vs **dense FP32** we far exceed it. Vs **already-sparse FP32
VDB** the deterministic codec yields ~**10–25×**; vs sparse FP16 ~**5–12×**. The headline
20–100× is baseline-dependent — state the baseline when quoting ratios. The **neural** slot
(§4.6) is the path to push toward 50–100× *vs sparse* if needed. Per-channel occupancy and
codec choice (velocity=Q16) shift these numbers; the encoder reports actual ratios per clip.

### 4.6 Neural codec slot (future, hybrid)
`NEURAL_HASH` (codecId≥5): per-frame Instant-NGP/fVDB-style hash-grid field, temporally
warm-started from frame N−1 weights. Two decode modes behind the same interface:
(a) **bake-to-brick** — evaluate the field into the same FP16 atlas (raymarcher unchanged);
(b) **inline eval** — evaluate per sample during march (heavier). Packet format already
carries `codecId` + `CodecRegistry`, so no format break. Deferred until deterministic path
ships and is measured.

---

## 5. End-to-end frame dispatch flow (how Phase 1/2 feed 3/4)

Queues: **transfer** (async upload), **compute** (decode), **graphics** (march + composite).
```
CPU streamer: pick frame N, diff topology vs cache, build decode-request list (visible + prefetch N+1)
   │
   ├─[transfer] copy compressed packets → compressed ring SSBO ; copy topology deltas
   │      fence ──────────────────────────────────────────────┐
   ├─[compute] D1 brick_decode (indirect)  ◄──────────────────┘  (wait fence)
   │      imageStore → atlas ; D2 barrier (compute-write → shader-read)
   │      atlas ready ─────────────────────────────────────────┐
   ├─[graphics] Phase 4 HDDA raymarch (half-res) ◄────────────┘
   │      reads topology SSBO (PNanoVDB) + atlas ; clips to FrameHeader AABB (G2)
   │      low-res transmittance/shadow volume ; velocity-guided temporal reproj + upsample
   │      writes final color
   └─ ring eviction: mark evicted brickSlot=0xFFFFFFFF ; recycle slots (LRU)
```
Double-buffer the atlas ring + compressed ring so frame N renders while N+1 decodes.

---

## 6. Phase 3 / 4 hooks (designed-for, not yet detailed)
- **Phase 3 streaming:** compressed ring SSBO (64–256 MB), atlas brick ring (§ below),
  LRU eviction keyed by `(frame, leafOrdinal)`, prefetch N+1, topology delta cache.
- **Phase 4 render:** HDDA over PNanoVDB (upper/lower child_mask skips, leaf value_mask /
  `subOccupancy`), clip to G2 AABB, low-res transmittance volume (e.g. 128³ R16F), velocity-
  guided reprojection with neighborhood clamp, half-res → full-res upsample.

**Atlas ring budget (tunable).** M1: **brick = 8³ = 512 texels, no apron** (§4.4 clamp).
Physical packing recommendation: `Atlas0 = RGBA16F (density, temperature, vel.x, vel.y)`,
`Atlas1 = R16F (vel.z)`. Slots on an 8-voxel 3D grid: `atlasDim = 8 * cbrt(numSlots)`.
Example `numSlots = 32768` → atlas 256³: Atlas0 ≈ 134 MB, Atlas1 ≈ 33 MB ⇒ ~167 MB working
set. Scale `numSlots` to VRAM (Apple Silicon unified memory allows more). R8 density halves
Atlas0. **If the apron is adopted later** (9³/10³ slots), multiply slot texels by ~1.4×/2×
and re-derive `atlasDim` and the budget accordingly.

---

## 7. Portability checklist (MoltenVK / cross-vendor)
- [x] FP16 only via `packHalf2x16` in SSBOs; atlas R16F/R8 for sampling (G1).
- [x] Decode via `imageStore` to R16F/R8 3D storage image; single compute→read barrier (no
      per-brick copy). Requires storage-image support for R16F/R8 (present on MoltenVK).
- [x] Offset-based PNanoVDB (no BDA required).
- [x] No mandatory subgroup ops; decode is per-workgroup independent.
- [ ] Verify at bring-up: `vkGetPhysicalDeviceFormatProperties` for R16F/R8_UNORM 3D storage
      images (`VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT`); confirm 3D texture size ≥ atlasDim.
      Fallback if a driver lacks it: RGBA16F packing (mandatory) or staging+copy.
- [ ] Feature-gate any NVIDIA fast path (BC6H / CUDA / subgroup) behind `codecId`/caps.

## 8. Bring-up milestones
1. **M1 (Phase 1a):** .vdb → inline FP16 NanoVDB → PNanoVDB unmodified → full-res march. Proves traversal.
2. **M2 (Phase 1b):** quantized leaves (Q8/Q16) + per-leaf min/max + tight AABB (G2) + header fields (G3).
3. **M3 (Phase 2):** HAAR_Q8 encoder + GPU decoder + atlas ring; measure ratio vs baselines (§4.5).
4. **M4 (Phase 3):** async streaming + LRU + prefetch; sustain 24–30 fps at 1024³.
5. **M5 (Phase 4):** HDDA + transmittance + temporal reproj/upsample; half-res → full-res quality.
6. **M6 (optional):** neural codec slot; NVIDIA fast path.

## 9. Open questions / risks
- Exact active-leaf count per clip drives atlas/ring sizing — measure on representative content.
- Velocity precision vs reprojection artifacts: Q16 default, validate.
- Atlas edge filtering: M1 uses 8³ + UV clamp [0.5/8, 7.5/8] (no bleed). Evaluate a 1-voxel
  apron (9³/10³ slots) on real smoke; weigh ~1.4–2× slot memory vs restored edge interpolation.
- MoltenVK 3D-texture size / storage-image format limits: verify atlasDim fits and R16F/R8
  storage images work; tile atlas if needed.
- Delta-frame topology diffing cost vs upload savings: benchmark at M4.
- Ratio claims must always name the baseline (§4.5).

---
*Sources grounding the PNanoVDB/NanoVDB facts: OpenVDB `PNanoVDB.h` (node constants, leaf
min/quantum, grid codecs, bbox flags) and the NanoVDB FAQ (Vulkan/GLSL/HLSL support,
pointer-less contiguous layout). See chat for links.*
