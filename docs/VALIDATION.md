# Validation record

Validated locally on 8 December 2026, Windows, Visual Studio 2022 (MSVC 19.44), CUDA Toolkit 12.6, SDL 3.4.22, NVIDIA GeForce RTX 2070 SUPER (compute capability 7.5, 40 SMs).

- Release configure/build: passed.
- CTest CPU correctness, CUDA correctness and invalid CLI input: 3/3 passed, no GPU skips.
- NVIDIA Compute Sanitizer memcheck: zero errors.
- NVIDIA Compute Sanitizer racecheck: zero hazards, errors or warnings.
- Every reference mode: validated before and after 30 benchmark trials.
- All six unfinished student modes: correctly rejected by validation with exit code 2.
- Live Logitech BRIO capture: grayscale, blur and partial histogram matched the CPU on acquired frames; no camera images were saved.
- Native SDL viewer: inspected ray-traced shadows/reflections and the filter before/after view; keyboard mode switching worked.

Automated test coverage includes odd lengths and image dimensions, deterministic expected pixel values, concentrated/random histograms and per-frame reset, ray misses/inside hits/nearest hits, blockers before and beyond the light, all rendering stages and several bounce caps. See `tests/tests.cpp` for the precise cases.

## Example measurements, not performance guarantees

Release, five warm-ups, 30 trials, generated input. Other desktop applications were running; these are smoke-test measurements, not controlled hardware comparisons. Device work excludes transfers; operation includes transfers and synchronization, excluding allocation and display.

| Workload | Settings | Median device work | Median operation |
| --- | --- | --- | --- |
| CUDA addition | 1,048,579 floats | 0.071 ms | 2.389 ms |
| CUDA Mandelbrot | 640×360, 128 iterations | 0.058 ms | 0.286 ms |
| CUDA blur | 640×360, 3×3 | 0.050 ms | 0.460 ms |
| CUDA histogram, global (brightness only) | 640×360 | 0.102 ms | 0.329 ms |
| CUDA histogram, partial (brightness only) | 640×360 | 0.050 ms | 0.299 ms |
| CUDA ray tracer | 640×360, 4 spheres, 2 reflection bounces | 0.600 ms | 0.835 ms |
| CUDA ray tracer | 1280×720, 16 spheres, 2 reflection bounces | 8.604 ms | 9.309 ms |

The two ray rows change both resolution and scene complexity, so they are not a controlled resolution-scaling experiment. Ask students to vary one setting at a time. Timings will differ with hardware, driver, precision, clock state and other workloads.

The GitHub workflow checks the CPU-only build on Linux. It does not claim CUDA execution or webcam testing on the hosted runner. Linux CUDA and camera hardware have not been exercised locally in this validation record.

## Full HD default update — 8 December 2026

The default compute/requested camera size is now 1920×1080 (nine times as many pixels as 640×360). Rebuilt Release and passed all three CTest checks. CPU/CUDA image comparisons were exact for the following workloads before and after timing; live BRIO blur also passed CPU comparison on three acquired frames.

Same Windows/RTX 2070 SUPER setup as above; three warm-ups and ten trials per backend, identical generated inputs. These are median **operation** times, including CUDA transfers and synchronization but excluding allocation, capture and display. The CPU backend is the course's single-threaded reference.

| Workload at 1920×1080 | CPU | CUDA |
| --- | --- | --- |
| Mandelbrot, 128 iterations | 234.34 ms | 1.70 ms |
| 3×3 blur | 56.95 ms | 3.08 ms |
| Ray tracer, 4 spheres, 2 reflection bounces | 250.63 ms | 7.58 ms |

Reproduce with `course --mode blur --benchmark --warmup 3 --runs 10`, then add `--backend cpu`. Replace `blur` with `mandelbrot` or `raytracer` for the other rows. For quick debugging at the previous workload, pass `--width 640 --height 360`.

## Painter effect — 8 December 2026

Restored the original CUDA Video effect as `--mode painter` and viewer key 6 (now key 4, immediately after Blur), preserving radius 5, six mean-RGB bins, the circular footprint, black padding, lowest-bin tie breaking and float color accumulation/truncation. The new app uses RGBA instead of the original BGRA storage.

- Release build and all three CTest checks passed. Painter fixtures cover the 81-sample disk, channel order, highest intensity, alpha, dominant-bin selection, ties and tiny images; random and odd-size images compare CPU/CUDA results.
- NVIDIA Compute Sanitizer memcheck passed with zero errors, including the painter cases.
- Full HD generated input and three live BRIO frames matched CPU/CUDA exactly. No camera images were saved.
- The unfinished student painter correctly failed validation with exit code 2.
- Inspected the before/after viewer and verified key 6 selects painter and C switches it to CPU.

At 1920×1080, with one warm-up and five measured trials, median operation time was **979.86 ms on the single-threaded CPU reference** and **8.76 ms on CUDA** (device work 5.98 ms). Same machine as above; these include CUDA transfers and synchronization, exclude camera/display and are not controlled hardware-comparison claims. Reproduce using `--mode painter --benchmark --warmup 1 --runs 5`, then add `--backend cpu`.

## Mouse navigation — 8 December 2026

Mandelbrot now anchors wheel and keyboard zoom at the pointer. Window coordinates are converted to render coordinates before testing the fitted image rectangle, so borders and display scaling are handled consistently. Ray-tracer left-drag changes yaw/pitch, with bounded pitch and drag cancellation on release, focus loss or mode change.

- Release build and all three CTest checks passed, including CPU/CUDA rendering after an off-center zoom and camera rotation.
- Navigation tests verify an invariant complex-plane point under the cursor, zoom round trips, fractional steps, scaled coordinates, letterboxing, zoom limits without drift, camera turn direction, unchanged camera origin and pitch/yaw limits.
- Visually checked wheel zoom on an off-center Mandelbrot feature in the native SDL viewer; the feature stayed under the pointer as the view magnified.

## Camera-relative movement — 8 December 2026

Rendering and movement now use the same forward/right/up camera basis. W/S moves along the viewing direction, including pitch; A/D strafes along the camera's right vector.

- Release build and all three CTest checks passed.
- Regression checks cover forward/back and left/right movement after 0, 90, 180 and 270 degree turns, alignment with the center viewing ray, and upward movement when looking up.
- CPU/CUDA rendering agrees after combined mouse rotation and movement. The Full HD default ray-tracer comparison also passed with zero channel error.

## Continuous keyboard navigation — 8 December 2026

The viewer now samples SDL's held-key state after pumping events, then applies time-based WASD movement and arrow-key rotation each frame. Discrete toggles ignore repeat events. Focus/mode/backend transitions reset the navigation clock; unfocused or minimized windows do not navigate.

- Release build and all three CTest checks passed, including CPU and real CUDA execution.
- Navigation regression checks simulate 4, 15, 30, 60 and 144 FPS: one second of held forward input moves three units at every rate, and held right-arrow input turns 1.5 radians.
- Checks cover normalized diagonal speed, response on the first held frame, stopping on release, opposing keys cancelling, zero-time resets, a bounded step after long stalls, and the pitch limit.
