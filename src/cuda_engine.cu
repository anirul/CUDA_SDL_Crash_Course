#include "course/cuda_engine.hpp"
#include "student_kernels.cuh"
#include <cuda_runtime.h>
#include <sstream>
#include <stdexcept>
namespace course {
namespace {
void check(cudaError_t e, const char *call) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string(call) + ": " + cudaGetErrorString(e));
}
#define CUDA_CHECK(call) check((call), #call)
template <class T> struct Buffer {
    T *data = nullptr;
    std::size_t capacity = 0;
    ~Buffer() {
        if (data)
            cudaFree(data);
    }
    void reserve(std::size_t n) {
        if (n <= capacity)
            return;
        T *next = nullptr;
        CUDA_CHECK(cudaMalloc(reinterpret_cast<void **>(&next), n * sizeof(T)));
        if (data)
            cudaFree(data);
        data = next;
        capacity = n;
    }
};
struct Events {
    cudaEvent_t start = nullptr, stop = nullptr;
    Events() {
        CUDA_CHECK(cudaEventCreate(&start));
        try {
            CUDA_CHECK(cudaEventCreate(&stop));
        } catch (...) {
            cudaEventDestroy(start);
            throw;
        }
    }
    ~Events() {
        cudaEventDestroy(start);
        cudaEventDestroy(stop);
    }
    void begin() { CUDA_CHECK(cudaEventRecord(start)); }
    double end() {
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        return ms;
    }
};
__global__ void add_kernel(const float *a, const float *b, float *out, int n, bool student) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = student ? student_add(a[i], b[i]) : a[i] + b[i];
}
__global__ void image_kernel(Mode mode, const Pixel *input, Pixel *output, Params p, Scene scene) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= p.width || y >= p.height)
        return;
    int i = y * p.width + x;
    switch (mode) {
    case Mode::Mandelbrot:
        output[i] = p.student ? student_mandelbrot(x, y, p) : mandelbrot_pixel(x, y, p);
        break;
    case Mode::Grayscale:
        output[i] = p.student ? student_grayscale(input[i]) : grayscale(input[i]);
        break;
    case Mode::Blur:
        output[i] = p.student ? student_blur(input, x, y, p.width, p.height)
                              : blur_pixel(input, x, y, p.width, p.height);
        break;
    case Mode::Painter:
        output[i] = p.student ? student_painter(input, x, y, p.width, p.height)
                              : painter_pixel(input, x, y, p.width, p.height);
        break;
    case Mode::Raytracer:
        output[i] = p.student ? student_trace(x, y, p, scene) : trace_pixel(x, y, p, scene);
        break;
    default:
        break;
    }
}
using DeviceHistogram = unsigned int[histogram_channels][histogram_bins];
static_assert(sizeof(DeviceHistogram) == sizeof(Histogram), "Histogram layouts must match");

__device__ void count_pixel(Pixel pixel, DeviceHistogram &bins, bool student) {
    if (student)
        student_histogram(pixel, bins[brightness_channel]);
    else
        atomicAdd(&bins[brightness_channel][luminance(pixel)], 1u);
    atomicAdd(&bins[red_channel][pixel.r], 1u);
    atomicAdd(&bins[green_channel][pixel.g], 1u);
    atomicAdd(&bins[blue_channel][pixel.b], 1u);
}
__global__ void histogram_global(const Pixel *input, DeviceHistogram *out, int n, bool student) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        count_pixel(input[i], *out, student);
}
__global__ void histogram_partial(const Pixel *input, DeviceHistogram *partial, int n, bool student) {
    __shared__ DeviceHistogram bins;
    const int bin = threadIdx.x;
    for (int channel = 0; channel < histogram_channels; ++channel)
        bins[channel][bin] = 0;
    __syncthreads();
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
        count_pixel(input[i], bins, student);
    __syncthreads();
    for (int channel = 0; channel < histogram_channels; ++channel)
        partial[blockIdx.x][channel][bin] = bins[channel][bin];
}
__global__ void reduce_histogram(const DeviceHistogram *partial, DeviceHistogram *out, int blocks) {
    const int channel = blockIdx.x, bin = threadIdx.x;
    unsigned int sum = 0;
    for (int b = 0; b < blocks; ++b)
        sum += partial[b][channel][bin];
    (*out)[channel][bin] = sum;
}
} // namespace
struct CudaEngine::Impl {
    int device;
    Buffer<Pixel> input, output;
    Buffer<DeviceHistogram> bins, partial;
    Buffer<float> a, b, c;
    Events events;
    explicit Impl(int d) : device(d) {}
};
bool CudaEngine::available() {
    int n = 0;
    return cudaGetDeviceCount(&n) == cudaSuccess && n > 0;
}
std::string CudaEngine::devices() {
    int n = 0;
    CUDA_CHECK(cudaGetDeviceCount(&n));
    std::ostringstream os;
    int runtime = 0, driver = 0;
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
    CUDA_CHECK(cudaDriverGetVersion(&driver));
    os << "CUDA runtime " << runtime << ", driver API " << driver << "\n";
    for (int i = 0; i < n; ++i) {
        cudaDeviceProp p{};
        CUDA_CHECK(cudaGetDeviceProperties(&p, i));
        os << i << ": " << p.name << ", compute " << p.major << "." << p.minor << ", "
           << p.multiProcessorCount << " SMs\n";
    }
    return os.str();
}
CudaEngine::CudaEngine(int device) {
    int n = 0;
    CUDA_CHECK(cudaGetDeviceCount(&n));
    if (device < 0 || device >= n)
        throw std::runtime_error("CUDA device index is unavailable");
    CUDA_CHECK(cudaSetDevice(device));
    impl_ = std::make_unique<Impl>(device);
}
CudaEngine::~CudaEngine() {
    if (impl_)
        cudaSetDevice(impl_->device);
}
Timing CudaEngine::process(Mode mode, const Image &input, Image &output, Histogram &histogram,
                           const Params &p) {
    validate_params(p);
    auto &d = *impl_;
    CUDA_CHECK(cudaSetDevice(d.device));
    int n = p.width * p.height;
    bool source = mode != Mode::Mandelbrot && mode != Mode::Raytracer;
    if (source && input.size() != static_cast<std::size_t>(n))
        throw std::invalid_argument("Input dimensions mismatch");
    output.resize(n);
    d.input.reserve(n);
    d.output.reserve(n);
    int blocks = std::min((n + histogram_bins - 1) / histogram_bins, 256);
    if (mode == Mode::Histogram) {
        d.bins.reserve(1);
        if (p.partial_histogram)
            d.partial.reserve(blocks);
    }
    Scene scene = make_scene(p.spheres);
    // Allocation/setup excluded; buffers persist between frames.
    double total_start = milliseconds();
    if (source)
        CUDA_CHECK(
            cudaMemcpy(d.input.data, input.data(), n * sizeof(Pixel), cudaMemcpyHostToDevice));
    d.events.begin();
    if (mode == Mode::Histogram) {
        if (p.partial_histogram) {
            histogram_partial<<<blocks, histogram_bins>>>(d.input.data, d.partial.data, n, p.student);
            CUDA_CHECK(cudaGetLastError());
            reduce_histogram<<<histogram_channels, histogram_bins>>>(d.partial.data, d.bins.data, blocks);
        } else {
            CUDA_CHECK(cudaMemset(d.bins.data, 0, sizeof(DeviceHistogram)));
            histogram_global<<<blocks, histogram_bins>>>(d.input.data, d.bins.data, n, p.student);
        }
    } else
        image_kernel<<<dim3((p.width + 15) / 16, (p.height + 15) / 16), dim3(16, 16)>>>(
            mode, d.input.data, d.output.data, p, scene);
    double kernel = d.events.end();
    if (mode == Mode::Histogram) {
        CUDA_CHECK(cudaMemcpy(histogram.data(), d.bins.data, sizeof(DeviceHistogram),
                              cudaMemcpyDeviceToHost));
        output = input;
    } else {
        histogram = {};
        CUDA_CHECK(
            cudaMemcpy(output.data(), d.output.data, n * sizeof(Pixel), cudaMemcpyDeviceToHost));
    }
    return {kernel, milliseconds() - total_start};
}
Timing CudaEngine::add(const std::vector<float> &a, const std::vector<float> &b,
                       std::vector<float> &out, bool student) {
    if (a.empty() || a.size() != b.size() || a.size() > 100000000)
        throw std::invalid_argument("Addition needs equal arrays of 1..100M elements");
    auto &d = *impl_;
    CUDA_CHECK(cudaSetDevice(d.device));
    auto n = a.size();
    out.resize(n);
    d.a.reserve(n);
    d.b.reserve(n);
    d.c.reserve(n);
    double start = milliseconds();
    CUDA_CHECK(cudaMemcpy(d.a.data, a.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d.b.data, b.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    d.events.begin();
    add_kernel<<<(static_cast<int>(n) + 255) / 256, 256>>>(d.a.data, d.b.data, d.c.data,
                                                           static_cast<int>(n), student);
    double kernel = d.events.end();
    CUDA_CHECK(cudaMemcpy(out.data(), d.c.data, n * sizeof(float), cudaMemcpyDeviceToHost));
    return {kernel, milliseconds() - start};
}
} // namespace course
