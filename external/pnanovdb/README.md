# Vendored PNanoVDB

`PNanoVDB.h` is the pointer-less C99/GLSL/HLSL port of NanoVDB from the OpenVDB project.

- Upstream: https://github.com/AcademySoftwareFoundation/openvdb
- Path: `nanovdb/nanovdb/PNanoVDB.h`
- License: Apache-2.0 (Copyright Contributors to the OpenVDB Project)
- Vendored here so the GPU traversal layer is pinned and self-contained.

Consumed by Vibrant shaders (HDDA traversal / leaf access) and available to
`vibrant::core` / `vibrant::vk` via the `vibrant::pnanoVDB` CMake interface target.
See `DESIGN.md` §2 for the node layout constants it defines.
