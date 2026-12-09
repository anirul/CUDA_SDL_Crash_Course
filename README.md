# CUDA SDL Crash Course

A two-day **GPU Computing for Game Developers** workshop for C++ students with NVIDIA GPUs. CUDA does the compute; **SDL3 captures the webcam and displays the result**. No OpenCV is needed by the new app.

From CPU/GPU baselines to Mandelbrot, live image filters, histograms and a GPU sphere ray tracer. Includes working reference implementations, opt-in student exercises, CPU correctness checks and repeatable timing reports. Designed for individual work in a small class.

## Build

Requirements: CMake 3.24+, Git, an NVIDIA GPU and driver, a compatible CUDA Toolkit and C++17 compiler. On Windows, install Visual Studio 2022 with **Desktop development with C++**. The Windows x64 preset also uses the CUDA Visual Studio integration. On Linux, use a CUDA-supported GCC version and Ninja. Match your compiler and GPU to your CUDA Toolkit; the presets build for the GPU in the build machine.

SDL3 is downloaded and built automatically at a pinned 3.4.22 commit on first configure. An installed SDL3 >=3.2 can be used instead. An internet connection is needed for the first download. Do not initialize the legacy vcpkg submodule for this course.

### Windows ARM64 (PowerShell)

Open a Visual Studio 2022 Developer PowerShell targeting ARM64 with the C++ and CMake tools installed. Set `CUDA_PATH` to your native ARM64 CUDA Toolkit directory. From the repository root, run:

```powershell
cmake --preset windows-arm64
cmake --build --preset windows-arm64
ctest --preset windows-arm64
$course = ".\build\windows-arm64\course.exe"
& $course --list-devices
```

### Windows x64 (PowerShell)

```powershell
git clone https://github.com/anirul/CUDA_SDL_Crash_Course.git
cd CUDA_SDL_Crash_Course
cmake --preset windows
cmake --build --preset windows-release --parallel
ctest --preset windows-release
$course = './build/windows/Release/course.exe'
& $course --list-devices
& $course --mode raytracer
```

If CMake cannot find a CUDA toolset, repair/reinstall the CUDA integration for VS2022. Use Release for performance measurements. To build for a different GPU, explicitly set `CMAKE_CUDA_ARCHITECTURES` to its supported compute capability rather than `native`.

### Linux

Install the development packages required by [SDL's Linux backends](https://wiki.libsdl.org/SDL3/README-linux), including a window system backend and camera support. Then:

```sh
cmake --preset linux-release
cmake --build --preset linux-release --parallel
ctest --preset linux-release
./build/linux-release/course --mode raytracer
```

For CPU reference tests on a machine without CUDA or a display:

```sh
cmake --preset cpu-only
cmake --build --preset cpu-only
ctest --preset cpu-only
./build/cpu-only/course --backend cpu --headless --mode raytracer --verify
```

The CPU-only preset needs Ninja and a working C++ compiler. On Windows, run it from a Visual Studio developer terminal. To disable just the viewer in any CUDA build, set `-DCOURSE_ENABLE_SDL=OFF`.

## Update an existing checkout

Pulling updates the source; rebuild before launching the app again. Close a running viewer first so Windows can replace the executable.

```powershell
git pull --ff-only
cmake --build --preset windows-release --parallel
& ./build/windows/Release/course.exe --camera --mode painter
```

On Linux use the `linux-release` build preset and executable path instead.

## Try it

Commands below use the Windows `$course` variable above; on Linux replace `& $course` with `./build/linux-release/course`.

```powershell
& $course --mode baseline --size 1048579 --benchmark
& $course --mode mandelbrot
& $course --list-cameras
& $course --camera --mode grayscale
& $course --camera --mode blur
& $course --camera --mode painter
& $course --camera --mode histogram --histogram partial
& $course --mode raytracer --stage normals
& $course --mode raytracer --stage reflections --bounces 2
& $course --headless --mode raytracer --verify --output raytracer.ppm
& $course --benchmark --mode blur --width 1280 --height 720 --csv blur.csv
& $course --backend cpu --benchmark --mode blur --width 1280 --height 720 --csv blur-cpu.csv
```

Without `--camera`, the image exercises use a deterministic generated test image. Camera capture stays on the host: SDL3 converts the camera frame to RGBA, the app copies rows respecting their pitch, CUDA processes it, and SDL3 displays the downloaded image. This is intentionally easy to inspect. It is **not a zero-copy CUDA/graphics interop pipeline**. Camera frames are never saved unless you explicitly request `--output`.

If camera permission is requested, allow it through the operating system. Select another device using `--camera-index N`; unavailable devices and denied permissions produce a clear error. Close other apps that hold exclusive access. The generated input keeps every lab usable without a webcam.

### Viewer controls

| Key | Action |
| --- | --- |
| 1 / 2 / 3 / 4 / 5 / 6 | Mandelbrot / grayscale / blur / painter / histogram / ray tracer |
| C | Switch CPU and CUDA |
| Space | Freeze/unfreeze webcam input |
| H | Global atomic / shared per-block histogram |
| N | Normals / lighting / shadows / reflections |
| Mouse wheel / + / - | Zoom Mandelbrot around the pointer |
| Left mouse button + drag / hold Arrows | Look around the ray-traced scene |
| Hold W / S | Move forward/back along the ray-tracer camera's viewing direction |
| Hold A / D | Strafe left/right using the camera's right vector |
| Esc | Quit |

For Mandelbrot, hover over the image and scroll up to zoom in or down to zoom out; **+/−** (including the numeric keypad) use the same pointer anchor. The complex-plane point under the cursor stays in place. Scrolling over the surrounding borders does nothing. In the ray tracer, start a **left-button drag inside the image** to look right/left/up/down, then release to stop. Pitch is limited to prevent flipping over. Switching effects or losing window focus cancels the drag; the arrow keys remain available. Movement and rendering share the same forward/right/up camera basis: **W/S follow where you look**, including looking up or down, and **A/D strafe**. Turning around therefore keeps movement aligned with the view.

Left is the input and right is the filtered output in grayscale/blur/painter modes. Press **5** to see four labeled histograms below the input: brightness (weighted grayscale), red, green and blue. Each spans 0–255 and shows its own peak count. **H** switches the counting method for all four. The default compute and requested webcam resolution is **1920×1080 (Full HD)**: 2,073,600 pixels, nine times the original 640×360 workload, making CPU/GPU comparisons more visible. A resizable window is used; `--width` and `--height` select compute resolution, not window size. For quick debugging, use `--width 640 --height 360`. Press C to compare backends; use the operation timing or headless benchmarks when VSync or camera frame rate masks the difference on screen.

**Painter (4)** restores the oil-paint effect from the original CUDA Video example: gather a radius-5 disk (81 samples), group pixels into six bins by mean RGB intensity, then average the RGB colors of the most populated bin. The port preserves black padding outside the image, lowest-bin tie breaking and opaque output, while adapting BGRA to the app's RGBA layout. It runs on both CPU and CUDA, with live capture, freeze, validation and benchmarking. Its larger neighborhood makes it a useful CPU/GPU comparison. For repeatable timing use `--mode painter --benchmark`; add `--backend cpu` for the reference.

WASD and arrow keys are sampled every frame, without waiting for keyboard repeat. Movement is 3 world units per second and arrow look is 1.5 radians per second; diagonal movement is normalized. Releasing the keys stops movement. Navigation is inactive when the viewer loses focus, and its clock resets on focus, mode or backend changes; a single step is capped at 0.5 seconds after long stalls. CPU/GPU, freeze and stage toggles fire once per press.

## Follow the course

Start with [the lab guide](labs/README.md). The [two-day plan and slide mapping](docs/COURSE.md) cover the 09:30–12:30 and 13:30–16:30 sessions. [Instructor notes](docs/INSTRUCTOR.md) contain answers, expected behavior and optional extensions.

Reference mode works immediately. `--student` selects the intentionally unfinished functions in `src/student_kernels.cuh`; rebuild after editing. Each student implements one small milestone, checks it against the CPU, then measures it:

```powershell
& $course --headless --mode blur --student --verify --width 321 --height 181
& $course --benchmark --mode blur --student --width 1280 --height 720
```

An unfinished exercise prints `FAIL` and returns exit code 2 when validated. Every benchmark validates before timing. The included automated tests validate the references; use `--student --verify` to validate your own solutions. Reference answers are available openly for teaching, not hidden behind a separate branch.

LLMs are allowed: submit the result, a correctness check, a measured baseline and an explanation of the performance. A plausible screenshot alone is insufficient.

## Understand the numbers

- **Device work:** CUDA events around kernel work. Histogram timing includes clearing the global bins, or producing and reducing per-block bins.
- **Operation:** host elapsed time around transfers, device work, synchronization and readback. Device allocation and scene construction are outside this measurement; buffers persist across frames.
- **Viewer loop:** includes capture/copy, processing, texture upload and presentation. VSync can dominate this value. It is not the same as kernel time.
- CPU operation time covers its processing loop. It is a simple single-threaded reference, not a claim about the fastest possible CPU implementation.

Benchmarks use five warm-up runs and 30 measured runs by default, reporting median and p10/p90 operation times. CSV contains each trial. Record GPU/CPU, driver, build, resolution, scene, histogram method and ray stage with your results. Run the same input and settings on both backends. Headless benchmarks use generated input so camera motion and display timing cannot change the workload.

The CPU and CUDA references share pixel math to isolate execution differences. Independent tests check known grayscale/blur/painter values and ray geometry. Integer filters/histograms are deterministic; painter and ray colors allow one level of channel rounding error. Painter keeps the original float accumulation and truncates its final channels. CUDA fused multiply-add is disabled for comparable teaching baselines. Mandelbrot uses exact pixel comparison with this build configuration; if you change floating-point flags, investigate boundary differences before accepting them.

## Layout and provenance

| Location | Purpose |
| --- | --- |
| `src/main.cpp` | Command line, validation, warm-up and benchmark reports |
| `src/viewer.cpp` | SDL3 camera, input events, image display and timings |
| `src/cuda_engine.cu` | Persistent GPU buffers, launches, CUDA events and histogram variants |
| `src/student_kernels.cuh` | Exercise starting points |
| `include/course/core.hpp` | Shared reference pixel math and ray geometry |
| `src/cpu.cpp` | CPU reference loops, scene and generated image |
| `tests/tests.cpp` | Independent geometry/image checks and CPU/CUDA comparisons |
| `legacy/` | Original examples, slides and build files, excluded from the new build |

Derived from [Frédéric Dubouchet's CUDA Crash Course](https://github.com/anirul/CUDA_Crash_Course), at commit `13f1ad72728ded7e99003fd010769995ad981841`. The original Git history and BSD 3-Clause license are preserved. The original repository is unchanged. The legacy examples retain their original dependencies, including OpenCV; none are required by the new course app. The archived vcpkg submodule is optional and uninitialized by default.

This is a CUDA compute ray tracer with a linear sphere list. It does not use hardware ray-tracing APIs. BVH, path tracing, particles, auto-exposure, shared-memory blur and CUDA/graphics interop are optional extensions, not completed features.

Sphere intersection uses double intermediates to keep the large ground sphere numerically stable; ray storage and shading remain float. Account for this when discussing precision and GPU arithmetic throughput.
