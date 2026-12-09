# Two-day course map

Three students work individually, compare observations together and use the instructor's reference when a milestone takes too long. Core milestones take priority over optional optimization.

| Day | Time | Work | Evidence at the checkpoint |
| --- | --- | --- | --- |
| 1 | 09:30–10:15 | Deck 01: CPU/GPU, SIMT, memory, Lab 0 setup and addition | Device identified; all additions match |
| 1 | 10:15–11:15 | Lab 1: Mandelbrot, 2D mapping, bounds and divergence | Validated odd-size image |
| 1 | 11:15–12:30 | Deck 02 and Lab 2: webcam grayscale and blur | Live before/after view; known-value tests |
| 1 | 13:30–14:30 | Lab 3: brightness and RGB histograms, atomic contention | All 256 bins in each of the four histograms match the CPU and reset every frame |
| 1 | 14:30–15:30 | Profiling clinic: global vs partial histogram; transfers vs work | Repeated timings with one controlled change |
| 1 | 15:30–16:30 | Lab 4: camera rays, sphere roots and normal visualization | First GPU ray-traced scene |
| 2 | 09:30–10:30 | Lab 5: nearest hit, diffuse lighting and shadows | Correct occlusion, including blockers beyond the light |
| 2 | 10:30–12:30 | Lab 6: bounded iterative reflections, CPU comparison | Reflection milestone with explicit bounce cap |
| 2 | 13:30–14:30 | Scaling clinic: resolution, sphere count and bounces | Table of operation times and frame-budget cost |
| 2 | 14:30–15:30 | One optional extension, or consolidate core implementation | Measured improvement or explained non-improvement |
| 2 | 15:30–16:30 | Individual demos and discussion | Correctness, before/after measurements and explanation |

The schedule contains 12 teaching hours. There are no pair-work requirements.

## Mapping to the 2026 decks

Slide numbers are navigation hints for the course version used to build this repository; titles and lab names remain the stable identifiers if slides are inserted later.

| Deck | Section | Repository activity |
| --- | --- | --- |
| 01 — How GPUs Think | Lab 0 (around slide 21) | Addition, device discovery and CPU/GPU timing |
| 01 — How GPUs Think | Mandelbrot (around slides 23–26) | Lab 1 |
| 02 — Real-Time Graphics & Performance | Image filters (around slides 11–12) | Lab 2 |
| 02 — Real-Time Graphics & Performance | Atomics/histogram (around slides 13–15) | Lab 3; exposure is optional |
| 02 — Real-Time Graphics & Performance | Profiling clinic (around slides 19–20) | Controlled measurements; persistent buffers |
| 03 — Building a Ray Tracer | Camera and intersections (around slides 4–10) | Lab 4 |
| 03 — Building a Ray Tracer | Lighting/shadows (around slides 11–13) | Lab 5 |
| 03 — Building a Ray Tracer | Reflections and scaling (around slides 14–19) | Lab 6 and frame-budget discussion |

## Keep the scope achievable

The framework supplies window/camera handling, resource ownership and reporting. Students initially edit small device functions; then inspect and explain the launch code. A full renderer framework, cross-platform camera backend and graphics interop implementation are not two-day prerequisites.

The app defaults to 1920×1080 and four spheres so CPU/GPU differences are easier to observe. For initial development, explicitly use `--width 640 --height 360`, then return to Full HD after correctness. A student who finishes early can implement a tiled blur or exposure mapping; a student who needs more time can use the reference for earlier milestones and still build the ray tracer.

Explain CPU cores and CUDA arithmetic lanes as different units. A high-end CPU may have tens of cores and a GPU thousands of arithmetic lanes; these are examples, not an average or a performance ratio. Use the actual GPU name and SM count printed by the app. Discuss latency, throughput, control flow and memory traffic before comparing timings.
