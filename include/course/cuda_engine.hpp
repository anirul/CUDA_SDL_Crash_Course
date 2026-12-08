#pragma once
#include "course/core.hpp"
#include <memory>
namespace course {
class CudaEngine {
  public:
    explicit CudaEngine(int device = 0);
    ~CudaEngine();
    CudaEngine(const CudaEngine &) = delete;
    CudaEngine &operator=(const CudaEngine &) = delete;
    static bool available();
    static std::string devices();
    Timing process(Mode mode, const Image &input, Image &output, Histogram &histogram,
                   const Params &p);
    Timing add(const std::vector<float> &a, const std::vector<float> &b, std::vector<float> &out,
               bool student = false);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace course
