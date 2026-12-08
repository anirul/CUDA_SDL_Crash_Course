#include "course/app.hpp"
#include <SDL3/SDL.h>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>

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
    float scale = std::min(w / iw, h / ih);
    return {x + (w - iw * scale) / 2, y + (h - ih * scale) / 2, iw * scale, ih * scale};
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
    bool running = true, frozen = false, have_frame = !o.camera;
    double opened = milliseconds(), frame_ms = 0;
    Timing timing{};
    std::cout << "Viewer: 1 Mandelbrot, 2 gray, 3 blur, 4 painter, 5 histogram, 6 rays\n"
                 "Controls: C CPU/CUDA, Space freeze, H histogram, N ray stage, "
                 "+/- zoom, arrows/WASD camera, Esc exit\n";
    while (running) {
        double frame_start = milliseconds();
        SDL_Event event;
        while (SDL_PollEvent(&event)) {
            if (event.type == SDL_EVENT_QUIT)
                running = false;
            if (event.type == SDL_EVENT_CAMERA_DEVICE_DENIED)
                throw std::runtime_error("Camera permission denied");
            if (event.type == SDL_EVENT_CAMERA_DEVICE_REMOVED && camera)
                throw std::runtime_error("Camera disconnected");
            if (event.type == SDL_EVENT_KEY_DOWN) {
                auto key = event.key.key;
                if (key == SDLK_ESCAPE)
                    running = false;
                if (key >= SDLK_1 && key <= SDLK_6)
                    o.mode = static_cast<Mode>(key - SDLK_1);
                if (key == SDLK_SPACE)
                    frozen = !frozen;
                if (key == SDLK_C) {
                    if (!o.gpu && !gpu)
                        gpu = std::make_unique<CudaEngine>(o.device);
                    o.gpu = !o.gpu;
                }
                if (key == SDLK_H)
                    o.params.partial_histogram = !o.params.partial_histogram;
                if (key == SDLK_N)
                    o.params.stage = static_cast<Stage>((static_cast<int>(o.params.stage) + 1) % 4);
                if (key == SDLK_EQUALS || key == SDLK_PLUS)
                    o.params.zoom = std::min(o.params.zoom * 1.2f, 1000000.0f);
                if (key == SDLK_MINUS)
                    o.params.zoom = std::max(o.params.zoom / 1.2f, 0.001f);
                if (key == SDLK_LEFT)
                    o.params.yaw -= 0.05f;
                if (key == SDLK_RIGHT)
                    o.params.yaw += 0.05f;
                if (key == SDLK_UP)
                    o.params.pitch = std::min(o.params.pitch + 0.05f, 1.4f);
                if (key == SDLK_DOWN)
                    o.params.pitch = std::max(o.params.pitch - 0.05f, -1.4f);
                if (key == SDLK_W)
                    o.params.camera_z += 0.2f;
                if (key == SDLK_S)
                    o.params.camera_z -= 0.2f;
                if (key == SDLK_A)
                    o.params.camera_x -= 0.2f;
                if (key == SDLK_D)
                    o.params.camera_x += 0.2f;
            }
        }
        if (!running)
            break;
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
            float bottom = o.mode == Mode::Histogram ? 176.0f : 61.0f;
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
            if (o.mode == Mode::Histogram) {
                unsigned int peak = *std::max_element(histogram.begin(), histogram.end());
                sdl_check(SDL_SetRenderDrawColor(renderer.get(), 70, 210, 205, 255));
                for (int i = 0; i < 256; ++i) {
                    float h = peak ? 110.0f * histogram[i] / peak : 0;
                    SDL_FRect bar{10 + i * (ww - 20.0f) / 256, wh - 54.0f - h, (ww - 20.0f) / 256,
                                  h};
                    sdl_check(SDL_RenderFillRect(renderer.get(), &bar));
                }
            }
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
        sdl_check(SDL_RenderDebugText(renderer.get(), 12, wh - 22.0f,
                                      "C CPU/CUDA | Space freeze | H histogram | N ray "
                                      "stage | +/- zoom | arrows/WASD camera | Esc"));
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
