#include "course/app.hpp"
#include "course/navigation.hpp"
#include <SDL3/SDL.h>
#include <algorithm>
#include <array>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>

namespace course {
namespace {
void sdl_check(bool ok) {
    if (!ok)
        throw std::runtime_error(SDL_GetError());
}
struct SDLSession {
    SDLSession() { sdl_check(SDL_Init(SDL_INIT_VIDEO | SDL_INIT_CAMERA)); }
    ~SDLSession() { SDL_Quit(); }
};
using Window = std::unique_ptr<SDL_Window, decltype(&SDL_DestroyWindow)>;
using Renderer = std::unique_ptr<SDL_Renderer, decltype(&SDL_DestroyRenderer)>;
using Texture = std::unique_ptr<SDL_Texture, decltype(&SDL_DestroyTexture)>;
using Camera = std::unique_ptr<SDL_Camera, decltype(&SDL_CloseCamera)>;
using Surface = std::unique_ptr<SDL_Surface, decltype(&SDL_DestroySurface)>;
SDL_FRect fitted(float x, float y, float w, float h, int iw, int ih) {
    auto r = fitted_image(x, y, w, h, iw, ih);
    return {r.x, r.y, r.w, r.h};
}
void draw_histograms(SDL_Renderer *renderer, const Histogram &histogram, float width,
                     float top, float height) {
    constexpr const char *labels[] = {"Brightness", "Red", "Green", "Blue"};
    constexpr SDL_Color colors[] = {{234, 238, 243, 255}, {255, 111, 112, 255},
                                    {107, 220, 143, 255}, {105, 170, 255, 255}};
    const float gap = 10.0f;
    const float panel_width = (width - 3 * gap) / 2;
    const float panel_height = (height - gap) / 2;
    for (int channel = 0; channel < histogram_channels; ++channel) {
        const float x = gap + (channel % 2) * (panel_width + gap);
        const float y = top + (channel / 2) * (panel_height + gap);
        const SDL_FRect panel{x, y, panel_width, panel_height};
        sdl_check(SDL_SetRenderDrawColor(renderer, 32, 40, 53, 255));
        sdl_check(SDL_RenderFillRect(renderer, &panel));

        const auto &bins = histogram[channel];
        const auto peak = *std::max_element(bins.begin(), bins.end());
        const auto color = colors[channel];
        sdl_check(SDL_SetRenderDrawColor(renderer, color.r, color.g, color.b, 255));
        const auto label = std::string(labels[channel]) + "   peak " + std::to_string(peak);
        sdl_check(SDL_RenderDebugText(renderer, x + 6, y + 4, label.c_str()));
        const int plot_width = static_cast<int>(panel_width) - 12;
        const float plot_height = panel_height - 31;
        std::array<SDL_FRect, histogram_bins> bars;
        for (int bin = 0; bin < histogram_bins; ++bin) {
            const float h = peak ? plot_height * bins[bin] / peak : 0;
            const int left = bin * plot_width / histogram_bins;
            const int right = (bin + 1) * plot_width / histogram_bins;
            bars[bin] = {x + 6 + left, y + 16 + plot_height - h,
                         static_cast<float>(right - left), h};
        }
        sdl_check(SDL_RenderFillRects(renderer, bars.data(), histogram_bins));
        sdl_check(SDL_RenderDebugText(renderer, x + 6, y + panel_height - 11, "0"));
        sdl_check(SDL_RenderDebugText(renderer, x + panel_width - 30, y + panel_height - 11, "255"));
    }
}
} // namespace
int run_viewer(Options o) {
    SDLSession session;
    int count = 0;
    SDL_CameraID *cameras = SDL_GetCameras(&count);
    if (o.list_cameras) {
        for (int i = 0; i < count; ++i)
            std::cout << i << ": " << SDL_GetCameraName(cameras[i]) << '\n';
        SDL_free(cameras);
        if (count == 0)
            std::cout << "No webcams detected\n";
        return 0;
    }
    Camera camera(nullptr, SDL_CloseCamera);
    if (o.camera) {
        if (!cameras || o.camera_index >= count) {
            SDL_free(cameras);
            throw std::runtime_error(
                "Webcam not found; use --list-cameras or run without --camera");
        }
        SDL_CameraSpec spec{};
        spec.format = SDL_PIXELFORMAT_RGBA32;
        spec.colorspace = SDL_COLORSPACE_SRGB;
        spec.width = o.params.width;
        spec.height = o.params.height;
        spec.framerate_numerator = 30;
        spec.framerate_denominator = 1;
        camera.reset(SDL_OpenCamera(cameras[o.camera_index], &spec));
    }
    SDL_free(cameras);
    if (o.camera && !camera)
        throw std::runtime_error(SDL_GetError());
    Window window(SDL_CreateWindow("CUDA SDL Crash Course", 1100, 700, SDL_WINDOW_RESIZABLE),
                  SDL_DestroyWindow);
    sdl_check(bool(window));
    sdl_check(SDL_SetWindowMinimumSize(window.get(), 800, 480));
    Renderer renderer(SDL_CreateRenderer(window.get(), nullptr), SDL_DestroyRenderer);
    sdl_check(bool(renderer));
    SDL_SetRenderVSync(renderer.get(), 1);
    Texture input_texture(nullptr, SDL_DestroyTexture), output_texture(nullptr, SDL_DestroyTexture);
    std::unique_ptr<CudaEngine> gpu;
    if (o.gpu)
        gpu = std::make_unique<CudaEngine>(o.device);
    Image input = make_pattern(o.params.width, o.params.height), output;
    Histogram histogram{};
    int texture_w = 0, texture_h = 0, frames = 0;
    bool running = true, frozen = false, have_frame = !o.camera, looking = false;
    auto scene_rect = [&]() {
        int w = 0, h = 0;
        sdl_check(SDL_GetRenderOutputSize(renderer.get(), &w, &h));
        return fitted_image(10, 64, w - 20.0f, h - 64.0f - 61.0f, o.params.width, o.params.height);
    };
    auto render_position = [&](float window_x, float window_y) {
        SDL_FPoint point{};
        // Mouse coordinates are window units; the image is drawn in render pixels (HiDPI).
        sdl_check(SDL_RenderCoordinatesFromWindow(renderer.get(), window_x, window_y, &point.x,
                                                  &point.y));
        return point;
    };
    auto zoom_at_pointer = [&](float window_x, float window_y, float steps) {
        auto point = render_position(window_x, window_y);
        zoom_mandelbrot_at(o.params, scene_rect(), point.x, point.y, steps);
    };
    double opened = milliseconds(), frame_ms = 0, previous_input = opened;
    Timing timing{};
    std::cout << "Starting " << mode_name(o.mode)
              << (o.camera ? " with webcam input\n" : " with generated input\n");
    std::cout << "Viewer: 1 Mandelbrot, 2 gray, 3 blur, 4 painter, 5 histogram, 6 rays\n"
                 "Controls: C CPU/CUDA, Space freeze, H histogram, N ray stage, "
                 "wheel or +/- zoom at pointer, left-drag ray look, arrows/WASD camera, Esc exit\n";
    while (running) {
        double frame_start = milliseconds();
        bool reset_navigation = false;
        SDL_Event event;
        while (SDL_PollEvent(&event)) {
            if (event.type == SDL_EVENT_QUIT)
                running = false;
            if (event.type == SDL_EVENT_CAMERA_DEVICE_DENIED)
                throw std::runtime_error("Camera permission denied");
            if (event.type == SDL_EVENT_CAMERA_DEVICE_REMOVED && camera)
                throw std::runtime_error("Camera disconnected");
            if (event.type == SDL_EVENT_WINDOW_FOCUS_LOST ||
                event.type == SDL_EVENT_WINDOW_MINIMIZED || event.type == SDL_EVENT_WINDOW_HIDDEN)
                looking = false;
            if (event.type == SDL_EVENT_WINDOW_FOCUS_LOST ||
                event.type == SDL_EVENT_WINDOW_FOCUS_GAINED ||
                event.type == SDL_EVENT_WINDOW_MINIMIZED ||
                event.type == SDL_EVENT_WINDOW_RESTORED || event.type == SDL_EVENT_WINDOW_HIDDEN)
                reset_navigation = true;
            if (event.type == SDL_EVENT_MOUSE_WHEEL && o.mode == Mode::Mandelbrot) {
                float steps = event.wheel.direction == SDL_MOUSEWHEEL_FLIPPED ? -event.wheel.y
                                                                              : event.wheel.y;
                zoom_at_pointer(event.wheel.mouse_x, event.wheel.mouse_y, steps);
            }
            if (event.type == SDL_EVENT_MOUSE_BUTTON_DOWN &&
                event.button.button == SDL_BUTTON_LEFT && o.mode == Mode::Raytracer) {
                auto point = render_position(event.button.x, event.button.y);
                looking = contains(scene_rect(), point.x, point.y);
                // SDL automatically captures during a drag, including movement outside the window.
            }
            if (event.type == SDL_EVENT_MOUSE_BUTTON_UP && event.button.button == SDL_BUTTON_LEFT)
                looking = false;
            if (event.type == SDL_EVENT_MOUSE_MOTION && looking) {
                if (o.mode == Mode::Raytracer && (event.motion.state & SDL_BUTTON_LMASK))
                    look_by_mouse(o.params, event.motion.xrel, event.motion.yrel);
                else
                    looking = false;
            }
            if (event.type == SDL_EVENT_KEY_DOWN) {
                auto key = event.key.key;
                // Discrete actions fire once per press, never on operating-system repeats.
                if (!event.key.repeat) {
                    if (key == SDLK_ESCAPE)
                        running = false;
                    if (key >= SDLK_1 && key <= SDLK_6) {
                        o.mode = static_cast<Mode>(key - SDLK_1);
                        looking = false;
                        reset_navigation = true;
                    }
                    if (key == SDLK_SPACE)
                        frozen = !frozen;
                    if (key == SDLK_C) {
                        if (!o.gpu && !gpu)
                            gpu = std::make_unique<CudaEngine>(o.device);
                        o.gpu = !o.gpu;
                        reset_navigation = true;
                    }
                    if (key == SDLK_H)
                        o.params.partial_histogram = !o.params.partial_histogram;
                    if (key == SDLK_N)
                        o.params.stage =
                            static_cast<Stage>((static_cast<int>(o.params.stage) + 1) % 4);
                }
                if (o.mode == Mode::Mandelbrot && SDL_GetMouseFocus() == window.get()) {
                    bool in = key == SDLK_EQUALS || key == SDLK_PLUS || key == SDLK_KP_PLUS;
                    bool out = key == SDLK_MINUS || key == SDLK_KP_MINUS;
                    if (in || out) {
                        float x = 0, y = 0;
                        SDL_GetMouseState(&x, &y);
                        zoom_at_pointer(x, y, in ? 1.0f : -1.0f);
                    }
                }
            }
        }
        if (!running)
            break;
        double input_now = milliseconds();
        float seconds =
            reset_navigation ? 0 : static_cast<float>((input_now - previous_input) / 1000);
        previous_input = input_now;
        if (o.mode == Mode::Raytracer && SDL_GetKeyboardFocus() == window.get() &&
            !(SDL_GetWindowFlags(window.get()) & (SDL_WINDOW_MINIMIZED | SDL_WINDOW_HIDDEN))) {
            // PollEvent has pumped SDL's key state. Sample held keys once per rendered frame.
            const bool *keys = SDL_GetKeyboardState(nullptr);
            CameraInput controls;
            controls.forward = keys[SDL_SCANCODE_W];
            controls.backward = keys[SDL_SCANCODE_S];
            controls.left = keys[SDL_SCANCODE_A];
            controls.right = keys[SDL_SCANCODE_D];
            controls.look_left = keys[SDL_SCANCODE_LEFT];
            controls.look_right = keys[SDL_SCANCODE_RIGHT];
            controls.look_up = keys[SDL_SCANCODE_UP];
            controls.look_down = keys[SDL_SCANCODE_DOWN];
            update_camera(o.params, controls, seconds);
        }
        if (camera) {
            Uint64 timestamp = 0;
            SDL_Surface *borrowed = SDL_AcquireCameraFrame(camera.get(), &timestamp);
            if (borrowed) {
                try {
                    if (!frozen || !have_frame) {
                        Surface converted(nullptr, SDL_DestroySurface);
                        SDL_Surface *frame = borrowed;
                        if (frame->format != SDL_PIXELFORMAT_RGBA32) {
                            converted.reset(SDL_ConvertSurface(frame, SDL_PIXELFORMAT_RGBA32));
                            sdl_check(bool(converted));
                            frame = converted.get();
                        }
                        o.params.width = frame->w;
                        o.params.height = frame->h;
                        validate_params(o.params);
                        input.resize(static_cast<std::size_t>(frame->w) * frame->h);
                        sdl_check(SDL_LockSurface(frame));
                        for (int y = 0; y < frame->h; ++y)
                            std::memcpy(input.data() + y * frame->w,
                                        static_cast<unsigned char *>(frame->pixels) +
                                            y * frame->pitch,
                                        frame->w * sizeof(Pixel));
                        SDL_UnlockSurface(frame);
                        have_frame = true;
                    }
                } catch (...) {
                    SDL_ReleaseCameraFrame(camera.get(), borrowed);
                    throw;
                }
                SDL_ReleaseCameraFrame(camera.get(), borrowed);
            }
            if (!have_frame && milliseconds() - opened > 15000)
                throw std::runtime_error("No webcam frame after 15 seconds; check camera "
                                         "permissions or select another camera");
        }
        int ww = 0, wh = 0;
        sdl_check(SDL_GetRenderOutputSize(renderer.get(), &ww, &wh));
        sdl_check(SDL_SetRenderDrawColor(renderer.get(), 18, 23, 32, 255));
        sdl_check(SDL_RenderClear(renderer.get()));
        if (have_frame) {
            timing = o.gpu ? gpu->process(o.mode, input, output, histogram, o.params)
                           : process_cpu(o.mode, input, output, histogram, o.params);
            if (o.verify && !verify_result(o.mode, input, output, histogram, o.params))
                return 2;
            if (texture_w != o.params.width || texture_h != o.params.height) {
                texture_w = o.params.width;
                texture_h = o.params.height;
                input_texture.reset(SDL_CreateTexture(renderer.get(), SDL_PIXELFORMAT_RGBA32,
                                                      SDL_TEXTUREACCESS_STREAMING, texture_w,
                                                      texture_h));
                output_texture.reset(SDL_CreateTexture(renderer.get(), SDL_PIXELFORMAT_RGBA32,
                                                       SDL_TEXTUREACCESS_STREAMING, texture_w,
                                                       texture_h));
                sdl_check(bool(input_texture) && bool(output_texture));
            }
            sdl_check(SDL_UpdateTexture(input_texture.get(), nullptr, input.data(),
                                        texture_w * sizeof(Pixel)));
            sdl_check(SDL_UpdateTexture(output_texture.get(), nullptr, output.data(),
                                        texture_w * sizeof(Pixel)));
            bool paired =
                o.mode == Mode::Grayscale || o.mode == Mode::Blur || o.mode == Mode::Painter;
            const float chart_height = std::clamp(wh * 0.32f, 148.0f, 240.0f);
            float bottom = o.mode == Mode::Histogram ? chart_height + 61.0f : 61.0f;
            if (paired) {
                auto l = fitted(10, 64, ww / 2.0f - 15, wh - 64 - bottom, texture_w, texture_h);
                auto r = fitted(ww / 2.0f + 5, 64, ww / 2.0f - 15, wh - 64 - bottom, texture_w,
                                texture_h);
                sdl_check(SDL_RenderTexture(renderer.get(), input_texture.get(), nullptr, &l));
                sdl_check(SDL_RenderTexture(renderer.get(), output_texture.get(), nullptr, &r));
            } else {
                auto rect = fitted(10, 64, ww - 20.0f, wh - 64 - bottom, texture_w, texture_h);
                sdl_check(SDL_RenderTexture(renderer.get(), output_texture.get(), nullptr, &rect));
            }
            if (o.mode == Mode::Histogram)
                draw_histograms(renderer.get(), histogram, static_cast<float>(ww),
                                wh - 53.0f - chart_height, chart_height);
            ++frames;
        }
        sdl_check(SDL_SetRenderDrawColor(renderer.get(), 235, 240, 245, 255));
        if (o.mode == Mode::Grayscale || o.mode == Mode::Blur || o.mode == Mode::Painter) {
            sdl_check(SDL_RenderDebugText(renderer.get(), 12, 48, "INPUT"));
            sdl_check(SDL_RenderDebugText(renderer.get(), ww / 2.0f + 5, 48, "FILTERED OUTPUT"));
        }
        std::ostringstream status;
        status << mode_name(o.mode) << " | " << (o.gpu ? "CUDA" : "CPU")
               << (o.gpu && o.params.student ? " STUDENT" : " reference") << " | " << o.params.width
               << "x" << o.params.height << (frozen ? " FROZEN" : "");
        if (o.mode == Mode::Histogram)
            status << " | " << (o.params.partial_histogram ? "partial" : "global");
        if (o.mode == Mode::Mandelbrot)
            status << " | zoom " << std::fixed << std::setprecision(2) << o.params.zoom << "x";
        if (o.mode == Mode::Raytracer)
            status << " | " << stage_name(o.params.stage) << " | bounces " << o.params.bounces;
        sdl_check(SDL_RenderDebugText(renderer.get(), 12, 12, status.str().c_str()));
        std::ostringstream stats;
        stats << std::fixed << std::setprecision(2) << (o.gpu ? "Device work " : "CPU work ")
              << timing.kernel_ms << " ms | operation " << timing.total_ms
              << " ms | previous loop incl. display " << frame_ms << " ms";
        sdl_check(SDL_RenderDebugText(
            renderer.get(), 12, 28,
            have_frame ? stats.str().c_str() : "Waiting for camera permission / first frame..."));
        sdl_check(SDL_RenderDebugText(
            renderer.get(), 12, wh - 38.0f,
            "1 Mandelbrot | 2 Gray | 3 Blur | 4 Painter | 5 Histogram | 6 Rays"));
        const char *hint = "C CPU/CUDA | Space freeze | Esc";
        if (o.mode == Mode::Mandelbrot)
            hint = "Wheel or +/-: zoom at pointer | C CPU/CUDA | Esc";
        else if (o.mode == Mode::Raytracer)
            hint = "Left-drag / hold Arrows: look | Hold WASD: move | N stage | C CPU/CUDA | Esc";
        else if (o.mode == Mode::Histogram)
            hint = "C CPU/CUDA | Space freeze | H global/partial histogram | Esc";
        sdl_check(SDL_RenderDebugText(renderer.get(), 12, wh - 22.0f, hint));
        sdl_check(SDL_RenderPresent(renderer.get()));
        frame_ms = milliseconds() - frame_start;
        if (o.frames > 0 && frames >= o.frames)
            running = false;
        if (!have_frame)
            SDL_Delay(10);
    }
    if (!o.output.empty() && !output.empty())
        save_ppm(o.output, output, o.params.width, o.params.height);
    std::cout << "Viewer processed " << frames << " frames"
              << (o.camera ? " from webcam" : " from generated inputs") << "\n";
    return 0;
}
} // namespace course
