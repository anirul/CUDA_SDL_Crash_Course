# Student lab guide

Use the reference first, then edit `src/student_kernels.cuh`, rebuild, and add `--student`. The launch, bounds checks and buffers are supplied in `src/cuda_engine.cu`. Inspect them: you must be able to explain the mapping from a thread to an element or pixel. Do not copy a reference function without understanding it.

The commands below use PowerShell. For CLion or Visual Studio 2026 on Windows x64, set `$course = './build/windows-x64/course.exe'` and rebuild with `cmake --build --preset windows-x64 --parallel`. For Windows ARM64, the Visual Studio 2022 generator or Linux, use the matching preset and executable path in the [build instructions](../README.md#build).

## Lab 0 — Establish a baseline (30 minutes)

1. Run `& $course --list-devices` and record your GPU and SM count.
2. Run `& $course --mode baseline --benchmark --size 1048579`, then repeat with `--backend cpu`.
3. Implement `student_add`. Validate using `& $course --mode baseline --student --size 1048579`.
4. Find the kernel's bounds check. Explain why the deliberately odd size is useful. Try sizes 1, 257 and 1048579.

Checkpoint: every result matches, and you can explain why device time and operation time differ. Optional: try 128/256/512 threads per block, rebuilding each time. Keep the input fixed.

## Lab 1 — Draw Mandelbrot (60 minutes)

Implement `student_mandelbrot`: map a pixel center into the complex plane, iterate `z = z*z + c` from zero, stop at radius squared greater than four or the iteration limit, then apply the palette from the specification in `core.hpp`. Interior points are black.

```powershell
& $course --headless --mode mandelbrot --student --verify --width 321 --height 181
& $course --mode mandelbrot --student
& $course --benchmark --mode mandelbrot --student --iterations 256
```

Check `c=0` stays inside and `c=2` escapes on iteration two. In the viewer, hover over a feature and use the mouse wheel or **+/−** to zoom around it. Find the 16×16 launch in the wrapper and explain both bounds checks. Why do nearby lanes take different amounts of work? Optional: vary block shape with equal work, then measure. Escape-time fractals are sensitive to floating-point changes near boundaries; investigate mismatches instead of simply raising the tolerance.

## Lab 2 — Process the webcam (75 minutes)

Implement grayscale using the exact integer rule `(77*R + 150*G + 29*B + 128) >> 8`; output opaque RGBA. Implement a 3×3 blur into a **different output image**, clamping source coordinates to the closest edge. Add four before dividing each channel sum by nine for rounding.

```powershell
& $course --headless --mode grayscale --student --verify --width 321 --height 181
& $course --headless --mode blur --student --verify --width 321 --height 181
& $course --camera --mode blur --student
```

Test 1×1, an all-white image, an isolated white pixel and a white corner pixel. A constant image must stay constant. Press Space to freeze the webcam and C to compare the CPU. The left pane is input; the right is output. Without a webcam omit `--camera`.

Checkpoint: show the live view and explain why an in-place blur races. Optional: load a tile plus halo into shared memory. All threads must reach the barrier before any out-of-bounds thread exits; keep the reference unchanged and measure whether the optimization helped.

### Optional — Your original painter effect

Try `& $course --camera --mode painter` or press **4** in the viewer. Freeze the image with Space and compare CPU/CUDA with C. This restores the original CUDA Video oil-paint algorithm: a radius-5 circular neighborhood, six mean-RGB intensity bins and the average color of the most frequent bin. Black samples outside the image count toward the histogram; ties choose the lowest bin. This border policy is different from the blur's clamp-to-edge policy.

Implement `student_painter` as an optional extension, then run `& $course --headless --mode painter --student --verify --width 321 --height 181`. Explain why its per-pixel private histogram needs no atomics, while Lab 3's shared image histogram does. Check the circular footprint, RGB channel order, white input, black corners and tied bins. The reference uses normalized float channels and truncates the average back to bytes, matching the original effect.

## Lab 3 — Histogram and contention (60 minutes)

Press **5** to see four histograms of the same frame. Red, green and blue count the raw channel values. Brightness counts the weighted grayscale value. A pure red pixel contributes once at red 255, green 0, blue 0 and brightness 77. Each panel labels its own peak count.

Implement `student_histogram`: select the brightness bin and increment it with `atomicAdd`. Both CUDA methods call this function and supply the three RGB counts separately.

```powershell
& $course --headless --mode histogram --student --verify --histogram global
& $course --headless --mode histogram --student --verify --histogram partial
& $course --camera --mode histogram --student --histogram partial
& $course --benchmark --mode histogram --student --histogram global --csv global.csv
& $course --benchmark --mode histogram --student --histogram partial --csv partial.csv
```

Read both wrappers. The partial method clears four sets of 256 counters in each block, synchronizes, counts pixels, synchronizes again and writes its partial results. A second kernel adds the per-block results for each channel and bin. Explain each barrier. Compare all 1,024 counts with the CPU. Each histogram must sum to width × height. Repeat frames to check the reset and try red, blue and white pixels to distinguish the channels.

Checkpoint: explain why a single-bin image stresses atomics differently from a varied image. Optional: compute a luminance percentile and apply exposure in a second image pass. Auto-exposure is an extension; the supplied histogram view does not alter brightness.

## Profiling clinic (60 minutes)

Use Release, five warm-ups and 30 trials. Compare CPU work, CUDA device work and complete operation time. Save CSVs for identical inputs. Change only one variable at a time. Allocation is already outside the repeated processing path; find it in `CudaEngine::process`.

For grayscale, count at least four bytes read and four bytes written per pixel on the device. Derive effective bandwidth from that minimum traffic, explicitly stating the assumption. This excludes transfers and cache effects. For blur, neighboring pixels reuse data, so naive source-code load counts do not equal measured DRAM traffic. Use Nsight tools if available; a Roofline estimate is an explanation aid, not a substitute for measured memory traffic.

## Lab 4 — First rays and spheres (60 minutes)

Implement `student_trace` in stages. Start by reusing the supplied `camera_ray`, `intersect` and `closest_hit` helpers; read and explain their math. Generate one primary ray per pixel. Select the nearest positive hit. For `p.stage == Stage::Normals`, map the oriented normal from [-1,1] to [0,1]. Use the reference sky on a miss.

```powershell
& $course --mode raytracer --student --stage normals
& $course --headless --mode raytracer --student --stage normals --verify --width 321 --height 181
```

Checkpoint: sphere silhouettes, Y orientation, nearest overlap and miss background match. Left-drag inside the ray-traced image to look around (or use the arrow keys). Explain why a sphere behind the camera is ignored and why a ray starting inside a sphere uses the second root. Optional: implement the quadratic intersection yourself in a separate student helper.

## Lab 5 — Light and shadow (60 minutes)

Add diffuse lighting with the point light at (-3,6,-3), ambient 0.08 and diffuse scale 0.92. Follow the reference gamma conversion for display. In the shadow stage, offset the ray origin along the normal by 0.001 and test only up to the light distance minus 0.001. Preserve the normal-view stage.

```powershell
& $course --headless --mode raytracer --student --stage lighting --verify
& $course --headless --mode raytracer --student --stage shadows --verify
& $course --mode raytracer --student --stage shadows
```

Checkpoint: no self-shadow speckles; a sphere behind the light cannot block it. Explain why an unbounded shadow ray is wrong.

## Lab 6 — Reflections and the frame budget (120 minutes)

Extend the same function with an iterative loop. Track current ray, accumulated color and remaining contribution. Add local shading weighted by `(1-reflectivity)` and multiply the remaining contribution by reflectivity. Reflect using `d - 2*dot(d,n)*n`, offset the new origin, and stop at the bounce cap, a sky miss or a contribution below 0.001. Match the reference's bounded-energy behavior at the cap. `--bounces 0` means only the primary hit is shaded; `2` allows up to two reflection segments.

```powershell
& $course --headless --mode raytracer --student --verify --stage reflections --bounces 2
& $course --benchmark --mode raytracer --student --width 1280 --height 720 --spheres 16 --bounces 2 --csv rays.csv
```

Compare 640×360 and 1280×720; 4, 16 and 32 spheres; and 0, 1 and 4 bounces. Record full settings. There are roughly four times as many primary pixels when both dimensions double. The actual timing ratio also depends on hit rates, shadows and divergent reflection paths.

A 60 Hz frame lasts about 16.67 ms. Report what fraction your **operation** consumes, then include display and the game's other work before making an FPS claim. The app's downloaded display pipeline is part of that discussion.

## Final individual demonstration

Show one working live image effect and the ray tracer. Present a correctness check, baseline, one measured change and its explanation. State the limitations. If an LLM wrote code, explain the indices, memory accesses, synchronization and termination conditions yourself. Optional extensions: tiled blur, exposure, particles, BVH, progressive path tracing or CUDA/OpenGL interop. Pick one only after the core works.
