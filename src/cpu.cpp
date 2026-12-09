#include "course/core.hpp"
#include <chrono>
#include <fstream>
#include <stdexcept>
namespace course {
double milliseconds() {
    using C = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(C::now().time_since_epoch()).count();
}
void validate_params(const Params &p) {
    if (p.width < 1 || p.height < 1 || p.width > 8192 || p.height > 8192 ||
        static_cast<long long>(p.width) * p.height > 33554432)
        throw std::invalid_argument(
            "Image size must be positive, at most 8192 per axis and 32M pixels");
    if (p.iterations < 1 || p.iterations > 10000 || p.spheres < 1 || p.spheres > 64 ||
        p.bounces < 0 || p.bounces > 8)
        throw std::invalid_argument("iterations: 1..10000; spheres: 1..64; bounces: 0..8");
    if (!std::isfinite(p.zoom) || p.zoom < 0.001f || p.zoom > 1000000)
        throw std::invalid_argument("Invalid zoom");
}
Scene make_scene(int count) {
    if (count < 1 || count > 64)
        throw std::invalid_argument("Scene needs 1..64 spheres");
    Scene s{};
    s.count = count;
    s.spheres[0] = {{0, -1001, 3}, 1000, {0.65f, 0.65f, 0.65f}, 0.05f};
    if (count > 1)
        s.spheres[1] = {{-1.4f, 0, 3}, 1, {0.85f, 0.2f, 0.12f}, 0.2f};
    if (count > 2)
        s.spheres[2] = {{1.1f, -0.15f, 4}, 0.85f, {0.15f, 0.45f, 0.85f}, 0.65f};
    if (count > 3)
        s.spheres[3] = {{0, 0.6f, 6}, 1.2f, {0.2f, 0.75f, 0.3f}, 0.15f};
    for (int i = 4; i < count; ++i)
        s.spheres[i] = {{static_cast<float>((i % 8) - 4) * 0.85f, -0.6f, 8.0f + (i / 8) * 1.2f},
                        0.35f,
                        {0.7f, 0.5f, 0.2f},
                        0.25f};
    return s;
}
Image make_pattern(int w, int h) {
    Params p;
    p.width = w;
    p.height = h;
    validate_params(p);
    Image image(static_cast<std::size_t>(w) * h);
    for (int y = 0; y < h; ++y)
        for (int x = 0; x < w; ++x)
            image[y * w + x] = {static_cast<std::uint8_t>(255 * x / std::max(1, w - 1)),
                                static_cast<std::uint8_t>(255 * y / std::max(1, h - 1)),
                                static_cast<std::uint8_t>(((x / 16 + y / 16) % 2) * 255), 255};
    return image;
}
Timing process_cpu(Mode mode, const Image &input, Image &out, Histogram &histogram,
                   const Params &p) {
    validate_params(p);
    std::size_t n = static_cast<std::size_t>(p.width) * p.height;
    if (mode != Mode::Mandelbrot && mode != Mode::Raytracer && input.size() != n)
        throw std::invalid_argument("Input dimensions mismatch");
    out.resize(n);
    Scene scene = make_scene(p.spheres);
    auto start = milliseconds();
    histogram = {};
    for (int y = 0; y < p.height; ++y)
        for (int x = 0; x < p.width; ++x) {
            int i = y * p.width + x;
            switch (mode) {
            case Mode::Mandelbrot:
                out[i] = mandelbrot_pixel(x, y, p);
                break;
            case Mode::Raytracer:
                out[i] = trace_pixel(x, y, p, scene);
                break;
            case Mode::Grayscale:
                out[i] = grayscale(input[i]);
                break;
            case Mode::Blur:
                out[i] = blur_pixel(input.data(), x, y, p.width, p.height);
                break;
            case Mode::Painter:
                out[i] = painter_pixel(input.data(), x, y, p.width, p.height);
                break;
            case Mode::Histogram:
                ++histogram[brightness_channel][luminance(input[i])];
                ++histogram[red_channel][input[i].r];
                ++histogram[green_channel][input[i].g];
                ++histogram[blue_channel][input[i].b];
                out[i] = input[i];
                break;
            }
        }
    double elapsed = milliseconds() - start;
    return {elapsed, elapsed};
}
Comparison compare_images(const Image &a, const Image &b, unsigned int tolerance) {
    if (a.size() != b.size())
        throw std::invalid_argument("Comparison dimensions mismatch");
    Comparison result;
    for (std::size_t i = 0; i < a.size(); ++i) {
        unsigned int e = std::max({std::abs(int(a[i].r) - b[i].r), std::abs(int(a[i].g) - b[i].g),
                                   std::abs(int(a[i].b) - b[i].b), std::abs(int(a[i].a) - b[i].a)});
        result.max_error = std::max(result.max_error, e);
        if (e > tolerance)
            ++result.different_pixels;
    }
    return result;
}
void save_ppm(const std::string &path, const Image &image, int w, int h) {
    if (image.size() != static_cast<std::size_t>(w) * h)
        throw std::invalid_argument("PPM dimensions mismatch");
    std::ofstream f(path, std::ios::binary);
    if (!f)
        throw std::runtime_error("Cannot write " + path);
    f << "P6\n" << w << " " << h << "\n255\n";
    for (Pixel p : image) {
        char rgb[] = {char(p.r), char(p.g), char(p.b)};
        f.write(rgb, 3);
    }
    if (!f)
        throw std::runtime_error("Image write failed");
}
std::string mode_name(Mode m) {
    switch (m) {
    case Mode::Mandelbrot:
        return "mandelbrot";
    case Mode::Grayscale:
        return "grayscale";
    case Mode::Blur:
        return "blur";
    case Mode::Histogram:
        return "histogram";
    case Mode::Raytracer:
        return "raytracer";
    case Mode::Painter:
        return "painter";
    }
    return "unknown";
}
std::string stage_name(Stage stage) {
    switch (stage) {
    case Stage::Normals:
        return "normals";
    case Stage::Lighting:
        return "lighting";
    case Stage::Shadows:
        return "shadows";
    case Stage::Reflections:
        return "reflections";
    }
    return "unknown";
}
} // namespace course
