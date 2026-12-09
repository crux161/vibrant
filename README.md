# Vibrant

Apache-2.0 real-time volumetric compression & rendering pipeline built on
OpenVDB / NanoVDB / **PNanoVDB**, intended as an open replacement for proprietary
volumetric playback tools.

See **[DESIGN.md](DESIGN.md)** for the architecture, data structures, memory layout,
and compute dispatch flow (Phase 1 ingestion/layout + Phase 2 compression codec).

## Layout

| Target | Purpose | Vulkan? |
|---|---|---|
| `vibrant::core` | Packet format, Haar wavelet, quantization, brick codec, OpenVDB→NanoVDB ingest | **No** |
| `vibrant::vk` | Vulkan context, brick atlas, GPU brick decoder (`imageStore`) | Yes |
| `vibrant::pnanoVDB` | Vendored pointer-less PNanoVDB header (interface target) | n/a |
| `m1_bringup` | Headless M1 app: codec + ingest + GPU decode + read-back verify | links both |
| `vibrant_core_tests` | Dependency-free unit tests for the core math | No |

## Build (macOS / Apple Silicon, Homebrew deps)

Dependencies: `cmake`, `ninja`, a C++20 compiler, and (optionally) `openvdb`, `tbb`,
`molten-vk`, `vulkan-loader`, `vulkan-headers`, plus `glslc`/`glslangValidator`.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
./build/apps/m1_bringup/m1_bringup            # synthetic content
./build/apps/m1_bringup/m1_bringup path/to/x.vdb
```

Options: `-DVIBRANT_BUILD_VK=OFF` (core only), `-DVIBRANT_ENABLE_OPENVDB=OFF`,
`-DVIBRANT_BUILD_TESTS=OFF`.

## Status

M1 scaffold: core codec + OpenVDB ingestion compile and pass unit tests; the Vulkan
layer decodes a RAW_FP16 brick into an R16F atlas via `imageStore` and verifies it by
read-back. Next: benchmark HAAR_Q8 against real smoke/fire VDB sequences (M3).

## License

Apache-2.0. Vendored `PNanoVDB.h` is Apache-2.0, Copyright Contributors to the OpenVDB
Project (see `external/pnanovdb/README.md`).
