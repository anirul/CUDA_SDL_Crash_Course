#pragma once
#include "course/cuda_engine.hpp"
namespace course {
struct Options {
    Params params;
    Mode mode = Mode::Mandelbrot;
    bool gpu = true, headless = false, benchmark = false, verify = false, camera = false;
    bool baseline = false, list_cameras = false, list_devices = false;
    int device = 0, camera_index = 0, frames = 0, runs = 30, warmup = 5, size = 1048579;
    std::string output, csv;
};
bool verify_result(Mode mode, const Image &input, const Image &output, const Histogram &histogram,
                   const Params &p);
int run_viewer(Options options);
} // namespace course
