#pragma once
// Compile-ready exercise starting points. Select with --student, then rebuild after editing.
// Reference implementations are in core.hpp and cuda_engine.cu.
// Magenta/zero outputs deliberately fail validation until the exercises are completed.
namespace course {
__device__ inline float student_add(float a, float b) {
    // LAB 0: add the inputs. The calling kernel owns the bounds check.
    (void)a;
    (void)b;
    return 0;
}
__device__ inline Pixel student_mandelbrot(int x, int y, const Params &p) {
    // LAB 1: pixel centre -> complex coordinate -> escape iterations -> color.
    (void)x;
    (void)y;
    (void)p;
    return {255, 0, 255, 255};
}
__device__ inline Pixel student_grayscale(Pixel p) {
    // LAB 2 warm-up: implement the specified integer luminance rule.
    (void)p;
    return {255, 0, 255, 255};
}
__device__ inline Pixel student_blur(const Pixel *in, int x, int y, int w, int h) {
    // LAB 2: 3x3 mean with clamp-to-edge. Never overwrite the input.
    (void)in;
    (void)x;
    (void)y;
    (void)w;
    (void)h;
    return {255, 0, 255, 255};
}
__device__ inline Pixel student_painter(const Pixel *in, int x, int y, int w, int h) {
    // OPTIONAL LAB 2: radius-5 disk, six mean-RGB bins, dominant-bin color average.
    // Read black outside the image; ties pick the lowest bin. Output alpha is 255.
    (void)in;
    (void)x;
    (void)y;
    (void)w;
    (void)h;
    return {255, 0, 255, 255};
}
__device__ inline void student_histogram(Pixel p, unsigned int *bins) {
    // LAB 3: increment the brightness bin with atomicAdd. The wrapper counts RGB.
    (void)p;
    (void)bins;
}
__device__ inline Pixel student_trace(int x, int y, const Params &p, const Scene &scene) {
    // LABS 4-6: camera ray -> closest sphere -> normals -> lighting/shadows -> reflections.
    // p.stage chooses the milestone; p.bounces bounds the reflection loop.
    (void)x;
    (void)y;
    (void)p;
    (void)scene;
    return {255, 0, 255, 255};
}
} // namespace course
