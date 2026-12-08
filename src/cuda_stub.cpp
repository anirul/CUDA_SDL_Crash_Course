#include "course/cuda_engine.hpp"
#include <stdexcept>
namespace course {
struct CudaEngine::Impl {};
bool CudaEngine::available() {
    return false;
}
std::string CudaEngine::devices() {
    return "CUDA backend was not built\n";
}
CudaEngine::CudaEngine(int) {
    throw std::runtime_error("CUDA backend was not built; use --backend cpu");
}
CudaEngine::~CudaEngine() = default;
Timing CudaEngine::process(Mode, const Image &, Image &, Histogram &, const Params &) {
    throw std::runtime_error("CUDA unavailable");
}
Timing CudaEngine::add(const std::vector<float> &, const std::vector<float> &, std::vector<float> &,
                       bool) {
    throw std::runtime_error("CUDA unavailable");
}
} // namespace course
