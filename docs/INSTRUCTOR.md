# Instructor notes and answers

## Delivery

The expected route is individual work with frequent short reviews. Three students do not need assigned pairs or group roles. Start each lab with the working reference; switch to `--student` for implementation. If a student falls behind, let them use the reference for that milestone and continue toward the ray tracer.

The reference solutions are in `include/course/core.hpp` and `src/cuda_engine.cu`. The student file is deliberately small so setup does not consume the workshop. Before assigning optional GPU launch changes, explain the supplied framework and bounds checks.

## Answers to discussion prompts

| Prompt | Expected reasoning |
| --- | --- |
| Why can addition be slower on a GPU? | A small amount of arithmetic cannot amortize launch and transfer overhead. Compare operation time, not just device work. |
| Why 1,048,579 elements? | The count is not divisible by a usual block size. A rounded-up grid needs `i < n`; an out-of-range thread must not access memory. |
| Why isn't one CUDA core equivalent to one CPU core? | A CPU core includes sophisticated control, prediction and caches; GPU arithmetic lanes operate within SM execution resources. Different scheduling and latency/throughput goals make the counts incomparable. |
| Why can Mandelbrot diverge? | Lanes in a warp can escape at different iterations. Some lanes stop useful work while others continue. More occupancy is not automatically more useful throughput. |
| Why can neighboring pixels help memory access? | Consecutive lanes accessing consecutive pixels tend to form fewer memory transactions. Verify the actual mapping and element layout. |
| Why not blur in place? | A thread can read data another thread has already overwritten; there is no global ordering between blocks. Separate input and output solve this dependency. |
| Why atomics? | Many pixels can update the same bin. A plain increment loses updates because it is a read-modify-write operation. |
| Why does painter not need atomics? | Each output thread owns its six-bin neighborhood histogram. Other threads never update those bins. Private arrays can still create register or local-memory pressure; private does not mean free. |
| Why partial histograms? | Blocks aggregate in shared memory and later combine results. This changes contention and traffic but adds initialization/reduction overhead; it is not guaranteed faster for every image size. |
| Why two shared-memory barriers? | Everyone must see initialized bins before updates, and all updates must finish before bins are written out. |
| Why compare all histogram bins? | A wrong bin assignment can preserve the total. Check both exact bins and the total. |
| Why can an optimization leave FPS unchanged? | Transfers, CPU capture, texture upload, VSync or other frame work may dominate. Measure the part you changed and the full operation. |
| Which sphere root is correct? | Choose the nearest root in the allowed positive interval. If it is outside, try the other root; this handles rays starting inside a sphere. |
| Why limit a shadow ray? | A blocker behind the point light cannot cast that shadow. Offset the origin to avoid numerical self-intersections. |
| Why iterative reflections? | The state is a ray, accumulated color and contribution. A bounded loop makes work and termination explicit and avoids recursive device code. |
| Why do four times as many pixels not always take exactly four times as long? | Fixed overhead, utilization and different visibility/divergence patterns affect the ratio. |
| Is this hardware ray tracing? | No. Ordinary CUDA threads test spheres in a linear loop. Hardware APIs add acceleration-structure traversal/intersection facilities through APIs such as OptiX, DXR or Vulkan ray tracing. |

## Exact image specification

RGBA is four bytes in R,G,B,A order. All generated/filter outputs are opaque. Luminance is integer `(77R + 150G + 29B + 128) >> 8`; pure red/green/blue give 77/149/29. Blur averages a clamped 3×3 neighborhood and rounds using `(sum+4)/9`. In a 5×5 black image, an isolated center value of 255 gives 28 in its nine affected pixels. A white corner gives 113 at the corner and 57 at the two adjacent edge pixels.

Mandelbrot starts at zero, continues while squared radius <=4 and iteration count is below the limit, uses pixel centers and the palette in the reference. At `c=2`, two iterations are executed. A point at zero reaches the limit.

The ray-tracer ground is a large sphere and counts toward `--spheres`. At a reflection cap, remaining reflected energy is discarded. Thus zero bounces in the reflection stage is not identical to the lighting-only stage: reflective material still reduces its local diffuse contribution. This is a deliberate simple truncated reflection model, not an energy-complete path tracer.

## Assessment (per student)

- Correct output and useful tests: 40%.
- Fair measurements, full settings and uncertainty: 30%.
- Explanation of memory, mapping, synchronization and limits: 30%.

LLM assistance is welcome. Ask the student to explain a randomly selected bounds check, barrier or termination condition. Require a deliberate failing test followed by its correction. Do not award speedup credit when output changed.

## Optional extensions

- **Shared-memory blur:** add a halo and avoid conditional barriers. Benchmark against the simple cached global-memory version.
- **Histogram exposure:** use a percentile to select exposure, clamp gain and smooth over time. Preserve the fixed histogram reference.
- **Particles:** use a separate persistent position/velocity state and compare array-of-structures vs structure-of-arrays only after correctness.
- **Graphics interop:** replace readback/texture upload with a registered graphics buffer. Use a compatible explicitly created graphics context and follow map/unmap ownership. SDL's renderer texture is not assumed to expose a CUDA-registerable object.
- **BVH:** first verify closest hits against the linear scene; then measure traversal overhead across sphere counts.
- **Path tracing:** add deterministic per-pixel RNG state, progressive accumulation and reset on camera movement. Separate sample count from reflection depth.

## Validation and troubleshooting

`ctest` runs CPU known-value/geometry tests, CUDA comparisons when built with CUDA, and CLI invalid-size rejection. CUDA tests return skip code 77 only when no GPU is available; a skip is not a GPU pass. Tests cover tails, awkward image sizes, all histogram bins, concentrated/random histograms, reset behavior, ray stages and bounce caps.

For memory/synchronization checks on a CUDA machine, run the built test executable with NVIDIA Compute Sanitizer:

```powershell
compute-sanitizer --tool memcheck ./build/windows/Release/course_tests.exe --cuda
compute-sanitizer --tool racecheck ./build/windows/Release/course_tests.exe --cuda
```

The CPU-only GitHub workflow does not validate device execution or camera hardware. Verify those locally before teaching. Camera enumeration and capture vary with hardware and operating-system permissions; use generated input if a device is unavailable.

The sphere solver uses double-precision intermediates for the quadratic, with float ray storage and shading. This avoids cancellation artifacts from the large ground sphere. FP64 throughput varies widely across GPUs; changing that precision is a separate experiment that must preserve the image and shadow tests.
