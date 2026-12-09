#include "course/app.hpp"
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace course {
namespace {
int integer(const std::string &text) {
    std::size_t end = 0;
    int n = std::stoi(text, &end);
    if (end != text.size())
        throw std::invalid_argument("Invalid integer: " + text);
    return n;
}
Options parse(int argc, char **argv) {
    Options o;
    bool mode_selected = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto value = [&]() {
            if (++i >= argc)
                throw std::invalid_argument("Missing value for " + a);
            return std::string(argv[i]);
        };
        if (a == "--mode") {
            auto m = value();
            mode_selected = true;
            o.baseline = false;
            if (m == "baseline")
                o.baseline = true;
            else if (m == "mandelbrot")
                o.mode = Mode::Mandelbrot;
            else if (m == "grayscale")
                o.mode = Mode::Grayscale;
            else if (m == "blur")
                o.mode = Mode::Blur;
            else if (m == "painter")
                o.mode = Mode::Painter;
            else if (m == "histogram")
                o.mode = Mode::Histogram;
            else if (m == "raytracer")
                o.mode = Mode::Raytracer;
            else
                throw std::invalid_argument("Unknown mode: " + m);
        } else if (a == "--backend") {
            auto b = value();
            if (b != "cpu" && b != "cuda")
                throw std::invalid_argument("backend must be cpu or cuda");
            o.gpu = b == "cuda";
        } else if (a == "--width")
            o.params.width = integer(value());
        else if (a == "--height")
            o.params.height = integer(value());
        else if (a == "--iterations")
            o.params.iterations = integer(value());
        else if (a == "--spheres")
            o.params.spheres = integer(value());
        else if (a == "--bounces")
            o.params.bounces = integer(value());
        else if (a == "--frames")
            o.frames = integer(value());
        else if (a == "--runs")
            o.runs = integer(value());
        else if (a == "--warmup")
            o.warmup = integer(value());
        else if (a == "--size")
            o.size = integer(value());
        else if (a == "--device")
            o.device = integer(value());
        else if (a == "--camera-index")
            o.camera_index = integer(value());
        else if (a == "--output")
            o.output = value();
        else if (a == "--csv")
            o.csv = value();
        else if (a == "--histogram") {
            auto h = value();
            if (h != "global" && h != "partial")
                throw std::invalid_argument("histogram must be global or partial");
            o.params.partial_histogram = h == "partial";
        } else if (a == "--stage") {
            auto s = value();
            if (s == "normals")
                o.params.stage = Stage::Normals;
            else if (s == "lighting")
                o.params.stage = Stage::Lighting;
            else if (s == "shadows")
                o.params.stage = Stage::Shadows;
            else if (s == "reflections")
                o.params.stage = Stage::Reflections;
            else
                throw std::invalid_argument("Unknown ray stage");
        } else if (a == "--headless")
            o.headless = true;
        else if (a == "--benchmark")
            o.benchmark = true;
        else if (a == "--verify")
            o.verify = true;
        else if (a == "--camera")
            o.camera = true;
        else if (a == "--student")
            o.params.student = true;
        else if (a == "--list-cameras")
            o.list_cameras = true;
        else if (a == "--list-devices")
            o.list_devices = true;
        else
            throw std::invalid_argument("Unknown argument: " + a + " (use --help)");
    }
    if (o.camera && !mode_selected)
        o.mode = Mode::Grayscale;
    validate_params(o.params);
    if (o.frames < 0 || o.runs < 1 || o.runs > 10000 || o.warmup < 0 || o.warmup > 1000 ||
        o.size < 1 || o.size > 100000000 || o.device < 0 || o.camera_index < 0)
        throw std::invalid_argument("Invalid run count, size or device index");
    if (o.camera && (o.headless || o.benchmark || o.baseline))
        throw std::invalid_argument("Use the live viewer for --camera; use a frozen/synthetic "
                                    "input for repeatable headless benchmarks");
    if (o.params.student && !o.gpu)
        throw std::invalid_argument(
            "--student selects the CUDA exercises; CPU remains the reference");
    return o;
}
double percentile(std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    double x = q * (v.size() - 1);
    auto i = static_cast<std::size_t>(x);
    return v[i] + (v[std::min(i + 1, v.size() - 1)] - v[i]) * (x - i);
}
void report(const Options &o, const std::vector<Timing> &samples) {
    std::vector<double> kernel, total;
    for (auto t : samples) {
        kernel.push_back(t.kernel_ms);
        total.push_back(t.total_ms);
    }
    std::cout << std::fixed << std::setprecision(4) << "backend=" << (o.gpu ? "cuda" : "cpu")
              << " mode=" << (o.baseline ? "baseline" : mode_name(o.mode))
              << " resolution=" << o.params.width << "x" << o.params.height
              << " runs=" << samples.size() << "\n";
    std::cout << "implementation=" << (o.params.student ? "student" : "reference")
              << " stage=" << stage_name(o.params.stage) << " spheres=" << o.params.spheres
              << " bounces=" << o.params.bounces << " iterations=" << o.params.iterations
              << " n=" << o.size
              << " histogram=" << (o.params.partial_histogram ? "partial" : "global") << '\n';
    std::cout << (o.gpu ? "Device work" : "CPU work") << " median=" << percentile(kernel, .5)
              << " ms; operation median=" << percentile(total, .5)
              << " ms, p10=" << percentile(total, .1) << ", p90=" << percentile(total, .9)
              << " ms\n";
    if (!o.csv.empty()) {
        std::ofstream f(o.csv);
        if (!f)
            throw std::runtime_error("Cannot write CSV");
        f << "backend,mode,implementation,stage,width,height,n,iterations,spheres,bounces,"
             "histogram,trial,work_ms,"
             "operation_ms\n";
        for (std::size_t i = 0; i < samples.size(); ++i)
            f << (o.gpu ? "cuda" : "cpu") << ',' << (o.baseline ? "baseline" : mode_name(o.mode))
              << ',' << (o.params.student ? "student" : "reference") << ','
              << stage_name(o.params.stage) << ',' << o.params.width << ',' << o.params.height
              << ',' << o.size << ',' << o.params.iterations << ',' << o.params.spheres << ','
              << o.params.bounces << ',' << (o.params.partial_histogram ? "partial" : "global")
              << ',' << i << ',' << std::setprecision(9) << samples[i].kernel_ms << ','
              << samples[i].total_ms << '\n';
        if (!f)
            throw std::runtime_error("CSV write failed");
    }
}
int baseline(const Options &o) {
    std::vector<float> a(o.size), b(o.size), out(o.size), reference(o.size);
    for (int i = 0; i < o.size; ++i) {
        a[i] = static_cast<float>(i % 127);
        b[i] = static_cast<float>(i % 31) * 0.25f;
        reference[i] = a[i] + b[i];
    }
    std::unique_ptr<CudaEngine> gpu;
    if (o.gpu)
        gpu = std::make_unique<CudaEngine>(o.device);
    auto run = [&]() {
        if (gpu)
            return gpu->add(a, b, out, o.params.student);
        auto s = milliseconds();
        for (int i = 0; i < o.size; ++i)
            out[i] = a[i] + b[i];
        double t = milliseconds() - s;
        return Timing{t, t};
    };
    run();
    if (out != reference) {
        std::cerr << "FAIL: addition does not match CPU reference\n";
        return 2;
    }
    std::vector<Timing> samples;
    for (int i = 0; i < o.warmup; ++i)
        run();
    for (int i = 0; i < (o.benchmark ? o.runs : 1); ++i)
        samples.push_back(run());
    if (out != reference)
        throw std::runtime_error("Results changed during timing");
    std::cout << "PASS: all " << o.size << " additions match\n";
    report(o, samples);
    return 0;
}
} // namespace
bool verify_result(Mode mode, const Image &input, const Image &output, const Histogram &histogram,
                   const Params &p) {
    Image reference;
    Histogram expected{};
    Params ref = p;
    ref.student = false;
    process_cpu(mode, input, reference, expected, ref);
    auto comparison =
        compare_images(output, reference, mode == Mode::Raytracer || mode == Mode::Painter ? 1 : 0);
    bool pass =
        comparison.different_pixels == 0 && (mode != Mode::Histogram || expected == histogram);
    std::cout << (pass ? "PASS" : "FAIL")
              << ": CPU comparison, max channel error=" << comparison.max_error
              << ", pixels beyond tolerance=" << comparison.different_pixels;
    if (mode == Mode::Histogram) {
        const auto &brightness = histogram[brightness_channel];
        std::cout << ", count=" << std::accumulate(brightness.begin(), brightness.end(), 0ull)
                  << ", brightness/R/G/B bins " << (expected == histogram ? "match" : "differ");
    }
    std::cout << '\n';
    return pass;
}
int run(int argc, char **argv) {
    if (argc > 1 && std::string(argv[1]) == "--help") {
        std::cout
            << "CUDA SDL Crash Course\n"
               "--mode baseline|mandelbrot|grayscale|blur|painter|histogram|raytracer\n"
               "--backend cuda|cpu --device N --headless --camera --camera-index N\n"
               "  --camera starts in live grayscale unless you select a mode.\n"
               "--width N --height N --iterations N --size N --spheres N --bounces N\n"
               "--stage normals|lighting|shadows|reflections --histogram global|partial\n"
               "--verify --benchmark --runs 30 --warmup 5 --csv results.csv --output image.ppm\n"
               "--frames N (0: until closed) --student --list-devices --list-cameras\n"
               "Viewer: 1 Mandelbrot, 2 gray, 3 blur, 4 painter, 5 histogram, 6 rays; C CPU/CUDA;\n"
               "Mandelbrot: wheel or +/- zoom at pointer. Rays: left-drag or arrows to look.\n"
               "Space freeze; H histogram method; N ray stage; W/S forward/back; A/D strafe; Esc "
               "quit.\n";
        return 0;
    }
    Options o = parse(argc, argv);
    if (o.list_devices) {
        std::cout << CudaEngine::devices();
        return 0;
    }
    if (o.gpu)
        std::cout << CudaEngine::devices();
#ifdef NDEBUG
    std::cout << "Build: Release\n";
#else
    std::cout << "Build: Debug (use Release for measurements)\n";
#endif
    if (o.baseline)
        return baseline(o);
    if (o.list_cameras || (!o.headless && !o.benchmark)) {
#ifdef COURSE_HAS_SDL
        return run_viewer(o);
#else
        throw std::runtime_error(
            "SDL viewer was not built; use --headless or rebuild with COURSE_ENABLE_SDL=ON");
#endif
    }
    Image input = make_pattern(o.params.width, o.params.height), output;
    Histogram histogram{};
    std::unique_ptr<CudaEngine> gpu;
    if (o.gpu)
        gpu = std::make_unique<CudaEngine>(o.device);
    auto run_once = [&]() {
        return gpu ? gpu->process(o.mode, input, output, histogram, o.params)
                   : process_cpu(o.mode, input, output, histogram, o.params);
    };
    run_once();
    if ((o.verify || o.benchmark) && !verify_result(o.mode, input, output, histogram, o.params))
        return 2;
    std::vector<Timing> samples;
    for (int i = 0; i < (o.benchmark ? o.warmup : 0); ++i)
        run_once();
    for (int i = 0; i < (o.benchmark ? o.runs : std::max(1, o.frames)); ++i)
        samples.push_back(run_once());
    if (o.benchmark && !verify_result(o.mode, input, output, histogram, o.params))
        return 2;
    report(o, samples);
    if (!o.output.empty())
        save_ppm(o.output, output, o.params.width, o.params.height);
    return 0;
}
} // namespace course
int main(int argc, char **argv) {
    try {
        return course::run(argc, argv);
    } catch (const std::exception &e) {
        std::cerr << "Error: " << e.what() << '\n';
        return 1;
    }
}
