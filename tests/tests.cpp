#include "course/cuda_engine.hpp"
#include "course/navigation.hpp"
#include <iostream>
#include <numeric>
#include <stdexcept>

using namespace course;
void require(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
bool near(float a, float b) {
    return std::abs(a - b) < 0.0001f;
}
void painter_checks(CudaEngine *gpu = nullptr) {
    Params p;
    p.width = p.height = 13;
    Image input(169, Pixel{255, 255, 255, 7}), out;
    Histogram h{};
    auto run = [&]() {
        if (gpu)
            gpu->process(Mode::Painter, input, out, h, p);
        else
            process_cpu(Mode::Painter, input, out, h, p);
    };
    run();
    auto center = out[84];
    require(center.r == 255 && center.g == 255 && center.b == 255 && center.a == 255,
            "painter preserves white, clamps highest bin and makes alpha opaque");
    require(out[0].r == 0 && out[0].g == 0 && out[0].b == 0,
            "painter preserves original black padding at corners");
    require(out[6].r == 255, "painter top-edge majority remains white");

    // An 81-sample disk contains 11 blue pixels on its center row and 70 red pixels.
    // Both colors have the same mean RGB intensity, regardless of weighted luminance.
    input.assign(169, Pixel{255, 0, 0, 255});
    for (int x = 0; x < 13; ++x)
        input[6 * 13 + x] = {0, 0, 255, 255};
    run();
    center = out[84];
    require(center.r == 220 && center.g == 0 && center.b == 34,
            "painter circular footprint, RGB ordering and dominant-bin average");

    input.assign(169, Pixel{});
    for (int x = 0; x < 13; ++x)
        input[6 * 13 + x] = {255, 255, 255, 255};
    run();
    require(out[84].r == 0, "painter selects the most frequent bin, not the brightest");

    // Symmetric disk: 40 black samples, 40 white samples, one red center sample.
    for (int i = 0; i < 169; ++i)
        input[i] = i < 84 ? Pixel{} : Pixel{255, 255, 255, 255};
    input[84] = {255, 0, 0, 255};
    run();
    require(out[84].r == 0 && out[84].g == 0 && out[84].b == 0,
            "painter ties select the lowest intensity bin");

    p.width = p.height = 1;
    input.assign(1, Pixel{255, 255, 255, 255});
    run();
    require(out[0].r == 0 && out[0].a == 255, "painter tiny image uses black padding");
}
void navigation_tests() {
    auto image = fitted_image(10, 64, 1080, 575, 1920, 1080);
    require(near(image.h, 575) && std::abs(image.w - 1022.2222f) < .001f,
            "image fitting preserves aspect ratio");
    float x = image.x + image.w * .25f, y = image.y + image.h * .75f;
    Params p;
    require(zoom_mandelbrot_at(p, image, x, y, 1) && p.zoom > 1, "positive wheel delta zooms in");
    require(near(p.center_x - .75f / p.zoom, -1.25f) && near(p.center_y + .5f / p.zoom, .5f),
            "off-center complex point stays under cursor after zoom");
    require(!near(p.center_x, -.5f) && !near(p.center_y, 0),
            "off-center zoom moves the fractal center");
    zoom_mandelbrot_at(p, image, x, y, -1);
    require(near(p.zoom, 1) && near(p.center_x, -.5f) && near(p.center_y, 0),
            "zoom-in then zoom-out restores the view");
    require(!zoom_mandelbrot_at(p, image, image.x - 1, y, 1) && near(p.zoom, 1),
            "side letterbox does not zoom");
    auto tall = fitted_image(0, 0, 400, 900, 1920, 1080);
    require(!zoom_mandelbrot_at(p, tall, 200, 100, 1), "top letterbox does not zoom");
    require(!zoom_mandelbrot_at(p, {0, 0, 0, 0}, 0, 0, 1), "empty image does not zoom");

    Params scaled;
    zoom_mandelbrot_at(p, image, x, y, .5f);
    zoom_mandelbrot_at(scaled, {image.x * 2, image.y * 2, image.w * 2, image.h * 2}, x * 2, y * 2,
                       .5f);
    require(near(p.center_x, scaled.center_x) && near(p.center_y, scaled.center_y) &&
                near(p.zoom, scaled.zoom),
            "scaled render coordinates preserve the zoom anchor");
    p.zoom = 1000000;
    float center = p.center_x;
    require(!zoom_mandelbrot_at(p, image, x, y, 1) && p.center_x == center,
            "upper zoom limit does not drift");
    p.zoom = .001f;
    require(!zoom_mandelbrot_at(p, image, x, y, -1) && p.center_x == center,
            "lower zoom limit does not drift");

    Params camera;
    camera.width = camera.height = 3;
    camera.pitch = camera.yaw = 0;
    auto origin = camera_ray(1, 1, camera).origin;
    look_by_mouse(camera, 25, -25);
    auto ray = camera_ray(1, 1, camera);
    require(ray.direction.x > 0 && ray.direction.y > 0 && ray.direction.z > 0,
            "drag right/up turns the camera right/up");
    require(near(ray.origin.x, origin.x) && near(ray.origin.y, origin.y) &&
                near(ray.origin.z, origin.z),
            "mouse look does not move the camera origin");
    look_by_mouse(camera, -25, 25);
    require(near(camera.yaw, 0) && near(camera.pitch, 0), "opposite drags restore orientation");
    look_by_mouse(camera, 1000000, -1000000);
    require(std::abs(camera.yaw) <= 3.141593f && near(camera.pitch, 1.4f),
            "yaw wraps and upward pitch is bounded");
    look_by_mouse(camera, 0, 1000000);
    require(near(camera.pitch, -1.4f), "downward pitch is bounded");

    // World-space expectations for forward/right after 0, 90, 180 and 270 degree turns.
    const Vec3 forwards[] = {{0, 0, 1}, {1, 0, 0}, {0, 0, -1}, {-1, 0, 0}};
    const Vec3 rights[] = {{1, 0, 0}, {0, 0, -1}, {-1, 0, 0}, {0, 0, 1}};
    for (int turn = 0; turn < 4; ++turn) {
        Params moved;
        moved.width = moved.height = 3;
        moved.camera_x = 3;
        moved.camera_y = 4;
        moved.camera_z = 5;
        moved.yaw = turn * 1.57079632679f;
        moved.pitch = 0;
        auto initial_ray = camera_ray(1, 1, moved);
        move_camera(moved, 2, 0);
        Vec3 delta(moved.camera_x - 3, moved.camera_y - 4, moved.camera_z - 5);
        require(near(delta.x, 2 * forwards[turn].x) && near(delta.y, 0) &&
                    near(delta.z, 2 * forwards[turn].z),
                "forward movement follows rotated view");
        require(near(dot(delta, initial_ray.direction), 2),
                "movement and center ray share the same forward direction");
        move_camera(moved, -2, 0);
        require(near(moved.camera_x, 3) && near(moved.camera_y, 4) && near(moved.camera_z, 5),
                "backward movement reverses forward movement after turning");
        move_camera(moved, 0, 2);
        require(near(moved.camera_x, 3 + 2 * rights[turn].x) && near(moved.camera_y, 4) &&
                    near(moved.camera_z, 5 + 2 * rights[turn].z),
                "right strafe follows rotated view");
        move_camera(moved, 0, -2);
        require(near(moved.camera_x, 3) && near(moved.camera_y, 4) && near(moved.camera_z, 5),
                "left strafe reverses right strafe after turning");
    }
    camera.camera_x = camera.camera_y = camera.camera_z = 0;
    camera.yaw = 0;
    camera.pitch = .5235987756f; // looking 30 degrees upward
    move_camera(camera, 2, 0);
    require(near(camera.camera_x, 0) && near(camera.camera_y, 1) &&
                near(camera.camera_z, 1.732050808f),
            "forward movement also follows camera pitch");
    auto basis = camera_basis(camera);
    require(near(dot(basis.forward, basis.right), 0) && near(dot(basis.forward, basis.up), 0) &&
                near(dot(basis.right, basis.up), 0),
            "camera basis remains orthogonal");
}
void held_key_navigation_tests() {
    CameraInput forward, diagonal, turn;
    forward.forward = true;
    diagonal.forward = diagonal.right = true;
    turn.look_right = true;
    // One second of held input must cover the same distance/angle at slow CPU and fast GPU rates.
    for (int fps : {4, 15, 30, 60, 144}) {
        Params straight, strafe, rotated;
        straight.pitch = strafe.pitch = rotated.pitch = 0;
        for (int frame = 0; frame < fps; ++frame) {
            update_camera(straight, forward, 1.0f / fps);
            update_camera(strafe, diagonal, 1.0f / fps);
            update_camera(rotated, turn, 1.0f / fps);
        }
        require(near(straight.camera_z, -3) && near(straight.camera_x, 0) &&
                    near(straight.camera_y, 1),
                "held forward moves three units in one second at every frame rate");
        Vec3 delta(strafe.camera_x, strafe.camera_y - 1, strafe.camera_z + 6);
        require(near(dot(delta, delta), 9) && near(delta.x, delta.z),
                "held diagonal movement has the same speed as forward movement");
        require(near(rotated.yaw, 1.5f), "held arrow turns at a time-based speed");
    }
    Params camera;
    camera.pitch = 0;
    update_camera(camera, forward, 1.0f / 60);
    require(camera.camera_z > -6, "movement starts on the first held frame without repeat delay");
    float stopped_z = camera.camera_z;
    for (int frame = 0; frame < 60; ++frame)
        update_camera(camera, {}, 1.0f / 60);
    require(camera.camera_z == stopped_z, "releasing the key stops movement without drift");
    CameraInput opposites;
    opposites.forward = opposites.backward = opposites.left = opposites.right = true;
    opposites.look_left = opposites.look_right = opposites.look_up = opposites.look_down = true;
    update_camera(camera, opposites, .25f);
    require(camera.camera_z == stopped_z && near(camera.camera_x, 0) && near(camera.yaw, 0) &&
                near(camera.pitch, 0),
            "opposing held keys cancel movement and rotation");
    update_camera(camera, forward, 0);
    require(camera.camera_z == stopped_z, "reset time after focus or mode change causes no jump");
    update_camera(camera, forward, 10);
    require(near(camera.camera_z - stopped_z, 1.5f), "long stalls bound the movement step");
    CameraInput upward;
    upward.look_up = true;
    for (int frame = 0; frame < 120; ++frame)
        update_camera(camera, upward, 1.0f / 60);
    require(near(camera.pitch, 1.4f), "held look up respects the pitch limit");
}
void cpu_tests() {
    navigation_tests();
    held_key_navigation_tests();
    painter_checks();
    require(luminance({255, 0, 0, 255}) == 77, "red luminance");
    require(luminance({0, 255, 0, 255}) == 149, "green luminance");
    require(luminance({0, 0, 255, 255}) == 29, "blue luminance");
    require(escape_iterations(0, 0, 128) == 128, "Mandelbrot interior");
    require(escape_iterations(2, 0, 128) == 2, "Mandelbrot escape");
    Params p;
    p.width = 5;
    p.height = 5;
    Image impulse(25);
    impulse[12] = {255, 255, 255, 255};
    Image out;
    Histogram h{};
    process_cpu(Mode::Blur, impulse, out, h, p);
    for (int y = 0; y < 5; ++y)
        for (int x = 0; x < 5; ++x)
            require(out[y * 5 + x].r == ((x >= 1 && x <= 3 && y >= 1 && y <= 3) ? 28 : 0),
                    "impulse blur neighborhood");
    impulse.assign(25, Pixel{});
    impulse[0] = {255, 255, 255, 255};
    process_cpu(Mode::Blur, impulse, out, h, p);
    require(out[0].r == 113 && out[1].r == 57 && out[5].r == 57 && out[6].r == 28,
            "clamped edge blur");
    p.width = p.height = 1;
    Image single{{17, 83, 251, 255}};
    process_cpu(Mode::Blur, single, out, h, p);
    require(compare_images(single, out, 0).different_pixels == 0, "one-pixel blur");
    p.width = 257;
    p.height = 1;
    Image constant(257, Pixel{255, 255, 255, 255});
    process_cpu(Mode::Histogram, constant, out, h, p);
    for (const auto &bins : h)
        require(bins[255] == 257 && std::accumulate(bins.begin(), bins.end(), 0u) == 257,
                "white histogram in every channel");
    p.width = 4;
    const Image swatches{{255, 0, 0, 255}, {255, 0, 0, 0}, {0, 0, 255, 255}, {255, 255, 255, 255}};
    process_cpu(Mode::Histogram, swatches, out, h, p);
    Histogram expected{};
    expected[red_channel][0] = 1;
    expected[red_channel][255] = 3;
    expected[green_channel][0] = 3;
    expected[green_channel][255] = 1;
    expected[blue_channel][0] = expected[blue_channel][255] = 2;
    expected[brightness_channel][29] = expected[brightness_channel][255] = 1;
    expected[brightness_channel][77] = 2;
    require(h == expected, "RGB and weighted brightness bins for four known pixels");
    Sphere sphere{{0, 0, 5}, 1, {1, 0, 0}, 0};
    float t = 0;
    require(intersect({{0, 0, 0}, {0, 0, 1}}, sphere, .001f, 100, t) && near(t, 4),
            "nearest sphere root");
    require(!intersect({{0, 0, 0}, {0, 0, -1}}, sphere, .001f, 100, t), "sphere behind camera");
    require(!intersect({{0, 0, 0}, {1, 0, 0}}, sphere, .001f, 100, t), "ray miss");
    Sphere ground{{0, -1001, 3}, 1000, {1, 1, 1}, 0};
    require(intersect({{0, 1, 3}, {0, -1, 0}}, ground, .001f, 100, t) && near(t, 2),
            "large sphere precision");
    require(!intersect({{0, 1, 3}, {0, 0, 0}}, ground, .001f, 100, t), "zero direction rejected");
    require(intersect({{0, 0, 5}, {0, 0, 1}}, sphere, .001f, 100, t) && near(t, 1),
            "inside sphere exit");
    Scene scene{};
    scene.count = 2;
    scene.spheres[0] = sphere;
    scene.spheres[1] = {{0, 0, 3}, 1, {0, 1, 0}, 0};
    t = 100;
    require(closest_hit({{0, 0, 0}, {0, 0, 1}}, scene, .001f, t) == 1 && near(t, 2),
            "closest sphere selection");
    scene.count = 1;
    scene.spheres[0] = sphere;
    require(blocked({0, 0, 0}, {0, 1, 0}, {0, 0, 10}, scene), "occluder before light");
    require(!blocked({0, 0, 0}, {0, 1, 0}, {0, 0, 2}, scene), "occluder beyond light");
    p.width = 3;
    p.height = 3;
    p.pitch = p.yaw = 0;
    auto ray = camera_ray(1, 1, p);
    require(near(ray.direction.x, 0) && near(ray.direction.y, 0) && near(ray.direction.z, 1),
            "camera center ray");
    p.width = 0;
    bool rejected = false;
    try {
        validate_params(p);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "invalid dimensions rejected");
}
void gpu_tests() {
    CudaEngine gpu;
    painter_checks(&gpu);
    for (int n : {1, 257, 1048579}) {
        std::vector<float> a(n), b(n), out;
        for (int i = 0; i < n; ++i) {
            a[i] = float(i % 127);
            b[i] = float(i % 31) * .25f;
        }
        gpu.add(a, b, out);
        for (int i = 0; i < n; ++i)
            require(out[i] == a[i] + b[i], "CUDA addition including tail");
    }
    for (auto size : {std::pair<int, int>{1, 1}, {17, 19}, {321, 181}}) {
        Params p;
        p.width = size.first;
        p.height = size.second;
        auto input = make_pattern(p.width, p.height);
        for (Mode mode : {Mode::Mandelbrot, Mode::Grayscale, Mode::Blur, Mode::Histogram,
                          Mode::Raytracer, Mode::Painter}) {
            for (int variant = 0; variant < (mode == Mode::Raytracer   ? 4
                                             : mode == Mode::Histogram ? 2
                                                                       : 1);
                 ++variant) {
                p.stage = static_cast<Stage>(variant);
                p.partial_histogram = variant != 0;
                Image actual, expected;
                Histogram h{}, e{};
                process_cpu(mode, input, expected, e, p);
                gpu.process(mode, input, actual, h, p);
                auto comparison = compare_images(
                    actual, expected, mode == Mode::Raytracer || mode == Mode::Painter ? 1 : 0);
                if (comparison.different_pixels)
                    std::cerr << mode_name(mode) << " " << p.width << "x" << p.height << " error "
                              << comparison.max_error << " pixels " << comparison.different_pixels
                              << '\n';
                require(comparison.different_pixels == 0, "CUDA/CPU image comparison");
                if (mode == Mode::Histogram)
                    require(h == e, "all 256 bins in each of four channels");
            }
        }
        for (int value : {0, 255, 83})
            for (bool partial : {false, true}) {
                input.assign(input.size(), Pixel{static_cast<std::uint8_t>(value),
                                                 static_cast<std::uint8_t>(value),
                                                 static_cast<std::uint8_t>(value), 255});
                p.partial_histogram = partial;
                Image out;
                Histogram h{};
                gpu.process(Mode::Histogram, input, out, h, p);
                for (const auto &bins : h)
                    require(bins[value] == input.size() &&
                                std::accumulate(bins.begin(), bins.end(), 0ull) == input.size(),
                            "histogram contention and reset in every channel");
            }
        unsigned int seed = 1234;
        for (auto &pixel : input) {
            seed = 1664525u * seed + 1013904223u;
            pixel = {static_cast<std::uint8_t>(seed), static_cast<std::uint8_t>(seed >> 8),
                     static_cast<std::uint8_t>(seed >> 16), 255};
        }
        for (bool partial : {false, true}) {
            p.partial_histogram = partial;
            Image a, b;
            Histogram h{}, e{};
            process_cpu(Mode::Histogram, input, a, e, p);
            gpu.process(Mode::Histogram, input, b, h, p);
            require(h == e, "random histogram exact bins");
        }
        Image painted_cpu, painted_gpu;
        Histogram h{}, e{};
        process_cpu(Mode::Painter, input, painted_cpu, e, p);
        gpu.process(Mode::Painter, input, painted_gpu, h, p);
        require(compare_images(painted_cpu, painted_gpu, 1).different_pixels == 0,
                "random painter colors and intensity-bin boundaries");
    }
    Params p;
    p.width = 127;
    p.height = 73;
    p.spheres = 32;
    for (int bounces : {0, 1, 4}) {
        p.bounces = bounces;
        Image input, a, b;
        Histogram h{}, e{};
        process_cpu(Mode::Raytracer, input, a, e, p);
        gpu.process(Mode::Raytracer, input, b, h, p);
        require(compare_images(a, b, 1).different_pixels == 0,
                "reflection bounce caps and larger scene");
    }
    p = Params{};
    p.width = 97;
    p.height = 55;
    look_by_mouse(p, 20, -10);
    move_camera(p, .2f, .1f);
    zoom_mandelbrot_at(p, {10, 20, 970, 550}, 250, 300, 3);
    for (auto mode : {Mode::Mandelbrot, Mode::Raytracer}) {
        Image input, a, b;
        Histogram h{}, e{};
        process_cpu(mode, input, a, e, p);
        gpu.process(mode, input, b, h, p);
        require(compare_images(a, b, mode == Mode::Raytracer ? 1 : 0).different_pixels == 0,
                "CPU/CUDA match after mouse navigation");
    }
}
int main(int argc, char **argv) {
    try {
        if (argc != 2)
            throw std::runtime_error("Use --cpu or --cuda");
        if (std::string(argv[1]) == "--cuda") {
            if (!CudaEngine::available()) {
                std::cout << "SKIP: no CUDA device\n";
                return 77;
            }
            gpu_tests();
        } else if (std::string(argv[1]) == "--cpu")
            cpu_tests();
        else
            throw std::runtime_error("Unknown test selection");
        std::cout << "PASS: " << argv[1] << " correctness tests\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
