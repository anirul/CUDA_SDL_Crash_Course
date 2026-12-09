#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>
#ifdef __CUDACC__
#define COURSE_HD __host__ __device__
#else
#define COURSE_HD
#endif
namespace course {
struct Pixel {
    std::uint8_t r = 0, g = 0, b = 0, a = 255;
};
static_assert(sizeof(Pixel) == 4, "RGBA pixels must occupy four bytes");
using Image = std::vector<Pixel>;
enum HistogramChannel {
    brightness_channel, red_channel, green_channel, blue_channel, histogram_channels
};
constexpr int histogram_bins = 256;
using ChannelBins = std::array<unsigned int, histogram_bins>;
using Histogram = std::array<ChannelBins, histogram_channels>;
enum class Mode { Mandelbrot, Grayscale, Blur, Painter, Histogram, Raytracer };
enum class Stage { Normals, Lighting, Shadows, Reflections };
struct Params {
    int width = 1920, height = 1080, iterations = 128, spheres = 4, bounces = 2;
    float zoom = 1, center_x = -0.5f, center_y = 0;
    float camera_x = 0, camera_y = 1, camera_z = -6, yaw = 0, pitch = -0.08f;
    Stage stage = Stage::Reflections;
    bool partial_histogram = false, student = false;
};
struct Timing {
    double kernel_ms = 0, total_ms = 0;
};
struct Vec3 {
    float x, y, z;
    COURSE_HD Vec3(float a = 0, float b = 0, float c = 0) : x(a), y(b), z(c) {}
    COURSE_HD Vec3 operator+(Vec3 b) const { return {x + b.x, y + b.y, z + b.z}; }
    COURSE_HD Vec3 operator-(Vec3 b) const { return {x - b.x, y - b.y, z - b.z}; }
    COURSE_HD Vec3 operator*(float s) const { return {x * s, y * s, z * s}; }
    COURSE_HD Vec3 operator*(Vec3 b) const { return {x * b.x, y * b.y, z * b.z}; }
};
COURSE_HD inline float dot(Vec3 a, Vec3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
COURSE_HD inline Vec3 unit(Vec3 v) {
    return v * (1.0f / sqrtf(dot(v, v)));
}
COURSE_HD inline int clamp_int(int x, int a, int b) {
    return x < a ? a : (x > b ? b : x);
}
COURSE_HD inline float clamp01(float v) {
    return fminf(1.0f, fmaxf(0.0f, v));
}
COURSE_HD inline Pixel color(Vec3 c) {
    return {static_cast<std::uint8_t>(255 * clamp01(c.x) + 0.5f),
            static_cast<std::uint8_t>(255 * clamp01(c.y) + 0.5f),
            static_cast<std::uint8_t>(255 * clamp01(c.z) + 0.5f), 255};
}
COURSE_HD inline unsigned int luminance(Pixel p) {
    return (77u * p.r + 150u * p.g + 29u * p.b + 128u) >> 8;
}
COURSE_HD inline Pixel grayscale(Pixel p) {
    auto v = static_cast<std::uint8_t>(luminance(p));
    return {v, v, v, 255};
}
COURSE_HD inline int escape_iterations(float cx, float cy, int limit) {
    float x = 0, y = 0;
    int k = 0;
    while (x * x + y * y <= 4.0f && k < limit) {
        float next = x * x - y * y + cx;
        y = 2 * x * y + cy;
        x = next;
        ++k;
    }
    return k;
}
COURSE_HD inline Pixel mandelbrot_pixel(int x, int y, const Params &p) {
    float cx = p.center_x + (3.0f * (x + 0.5f) / p.width - 1.5f) / p.zoom;
    float cy = p.center_y + (2.0f * (y + 0.5f) / p.height - 1.0f) / p.zoom;
    int k = escape_iterations(cx, cy, p.iterations);
    if (k == p.iterations)
        return {0, 0, 0, 255};
    return {static_cast<std::uint8_t>((k * 9) % 256), static_cast<std::uint8_t>((k * 5) % 256),
            static_cast<std::uint8_t>((k * 13) % 256), 255};
}
COURSE_HD inline Pixel blur_pixel(const Pixel *input, int x, int y, int w, int h) {
    unsigned int r = 0, g = 0, b = 0;
    for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
            Pixel p = input[clamp_int(y + dy, 0, h - 1) * w + clamp_int(x + dx, 0, w - 1)];
            r += p.r;
            g += p.g;
            b += p.b;
        }
    return {static_cast<std::uint8_t>((r + 4) / 9), static_cast<std::uint8_t>((g + 4) / 9),
            static_cast<std::uint8_t>((b + 4) / 9), 255};
}
// Port of legacy/Examples/Video/cuda_video.cu, using this app's RGBA layout.
// Keep the original circular footprint, black padding and lowest-bin tie break.
COURSE_HD inline Pixel painter_pixel(const Pixel *input, int x, int y, int w, int h) {
    constexpr int radius = 5, levels = 6;
    int counts[levels] = {};
    float reds[levels] = {}, greens[levels] = {}, blues[levels] = {};
    for (int dx = -radius; dx <= radius; ++dx) {
        for (int dy = -radius; dy <= radius; ++dy) {
            if (dx * dx + dy * dy > radius * radius)
                continue;
            int xx = x + dx, yy = y + dy;
            Pixel p{};
            if (xx >= 0 && xx < w && yy >= 0 && yy < h)
                p = input[yy * w + xx];
            float r = p.r / 255.0f, g = p.g / 255.0f, b = p.b / 255.0f;
            int bin = clamp_int(static_cast<int>((r + g + b) / 3.0f * levels), 0, levels - 1);
            ++counts[bin];
            reds[bin] += r;
            greens[bin] += g;
            blues[bin] += b;
        }
    }
    int best = 0;
    for (int bin = 1; bin < levels; ++bin)
        if (counts[bin] > counts[best])
            best = bin;
    // The center is always sampled, so the winning count cannot be zero.
    // Truncate as in the original effect, rather than using color()'s rounding.
    return {static_cast<std::uint8_t>(clamp01(reds[best] / counts[best]) * 255.0f),
            static_cast<std::uint8_t>(clamp01(greens[best] / counts[best]) * 255.0f),
            static_cast<std::uint8_t>(clamp01(blues[best] / counts[best]) * 255.0f), 255};
}
struct Ray {
    Vec3 origin, direction;
};
struct Sphere {
    Vec3 center;
    float radius;
    Vec3 albedo;
    float reflectivity;
};
struct Scene {
    Sphere spheres[64];
    int count = 0;
};
COURSE_HD inline bool intersect(Ray ray, Sphere s, float t_min, float t_max, float &t) {
    // Double intermediates avoid cancellation for the large ground sphere.
    // Ray storage/shading remain float. Precision is part of the benchmark contract.
    double ox = double(ray.origin.x) - s.center.x;
    double oy = double(ray.origin.y) - s.center.y;
    double oz = double(ray.origin.z) - s.center.z;
    double dx = ray.direction.x, dy = ray.direction.y, dz = ray.direction.z;
    double a = dx * dx + dy * dy + dz * dz;
    if (a == 0)
        return false;
    double b = ox * dx + oy * dy + oz * dz;
    double d = b * b - a * (ox * ox + oy * oy + oz * oz - double(s.radius) * s.radius);
    if (d < 0)
        return false;
    double root = (-b - sqrt(d)) / a;
    if (root < t_min || root > t_max) {
        root = (-b + sqrt(d)) / a;
        if (root < t_min || root > t_max)
            return false;
    }
    t = static_cast<float>(root);
    return true;
}
struct CameraBasis {
    Vec3 forward, right, up;
};
COURSE_HD inline CameraBasis camera_basis(const Params &p) {
    return {{sinf(p.yaw) * cosf(p.pitch), sinf(p.pitch), cosf(p.yaw) * cosf(p.pitch)},
            {cosf(p.yaw), 0, -sinf(p.yaw)},
            {-sinf(p.yaw) * sinf(p.pitch), cosf(p.pitch), -cosf(p.yaw) * sinf(p.pitch)}};
}
COURSE_HD inline Ray camera_ray(int x, int y, const Params &p) {
    const float tangent = 0.577350269f; // vertical field of view = 60 degrees
    float u = (2 * (x + 0.5f) / p.width - 1) * (static_cast<float>(p.width) / p.height) * tangent;
    float v = (1 - 2 * (y + 0.5f) / p.height) * tangent;
    auto basis = camera_basis(p);
    return {{p.camera_x, p.camera_y, p.camera_z},
            unit(basis.forward + basis.right * u + basis.up * v)};
}
COURSE_HD inline int closest_hit(Ray ray, const Scene &scene, float t_min, float &closest) {
    int found = -1;
    for (int i = 0; i < scene.count; ++i) {
        float t;
        if (intersect(ray, scene.spheres[i], t_min, closest, t)) {
            closest = t;
            found = i;
        }
    }
    return found;
}
COURSE_HD inline bool blocked(Vec3 point, Vec3 normal, Vec3 light, const Scene &scene) {
    Vec3 origin = point + normal * 0.001f, delta = light - origin;
    float distance = sqrtf(dot(delta, delta));
    float closest = distance - 0.001f;
    return closest_hit({origin, delta * (1.0f / distance)}, scene, 0.001f, closest) >= 0;
}
COURSE_HD inline Pixel trace_pixel(int x, int y, const Params &p, const Scene &scene) {
    Ray ray = camera_ray(x, y, p);
    Vec3 result(0, 0, 0);
    float beta = 1;
    int cap = p.stage == Stage::Reflections ? p.bounces : 0;
    for (int bounce = 0; bounce <= cap; ++bounce) {
        float closest = 1e30f;
        int i = closest_hit(ray, scene, 0.001f, closest);
        if (i < 0) {
            float t = 0.5f * (ray.direction.y + 1);
            result = result +
                     (Vec3(0.12f, 0.16f, 0.24f) * (1 - t) + Vec3(0.55f, 0.72f, 0.95f) * t) * beta;
            break;
        }
        Sphere s = scene.spheres[i];
        Vec3 point = ray.origin + ray.direction * closest;
        Vec3 normal = (point - s.center) * (1 / s.radius);
        if (dot(normal, ray.direction) > 0)
            normal = normal * (-1);
        if (p.stage == Stage::Normals)
            return color(normal * 0.5f + Vec3(0.5f, 0.5f, 0.5f));
        Vec3 light(-3, 6, -3), l = unit(light - point);
        float diffuse = fmaxf(0, dot(normal, l));
        if (p.stage >= Stage::Shadows && blocked(point, normal, light, scene))
            diffuse = 0;
        float reflection = p.stage == Stage::Reflections ? s.reflectivity : 0;
        result = result + s.albedo * ((0.08f + 0.92f * diffuse) * beta * (1 - reflection));
        beta *= reflection;
        if (beta < 0.001f)
            break;
        ray = {point + normal * 0.001f,
               unit(ray.direction - normal * (2 * dot(ray.direction, normal)))};
    }
    return color({sqrtf(clamp01(result.x)), sqrtf(clamp01(result.y)), sqrtf(clamp01(result.z))});
}
Scene make_scene(int count);
Image make_pattern(int width, int height);
void validate_params(const Params &p);
Timing process_cpu(Mode mode, const Image &input, Image &output, Histogram &histogram,
                   const Params &p);
void save_ppm(const std::string &path, const Image &image, int width, int height);
double milliseconds();
struct Comparison {
    unsigned int max_error = 0;
    std::size_t different_pixels = 0;
};
Comparison compare_images(const Image &a, const Image &b, unsigned int tolerance = 1);
std::string mode_name(Mode mode);
std::string stage_name(Stage stage);
} // namespace course
