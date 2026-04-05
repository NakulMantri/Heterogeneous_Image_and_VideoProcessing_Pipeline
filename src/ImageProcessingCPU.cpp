#include "ImageProcessing.hpp"

// If we are NOT compiling with GPU support, use this CPU fallback
#ifndef USE_GPU_KERNELS

namespace ImageProcessing {

    void applyGaussianBlur(const cv::Mat& input, cv::Mat& output) {
        if (input.empty()) return;
        
        // This is the CPU fallback simulating the GPU operation
        // In a real scenario, we use cv::GaussianBlur directly for CPU logic
        // But to simulate the 'pipeline latency reduction' comparison, we just call the optimized OpenCV CPU version.
        cv::GaussianBlur(input, output, cv::Size(5, 5), 1.5, 1.5);
    }

    void convertBGRtoRGB(const cv::Mat& input, cv::Mat& output) {
        if (input.empty()) return;
        
        cv::cvtColor(input, output, cv::COLOR_BGR2RGB);
    }

} // namespace ImageProcessing

#endif // !USE_GPU_KERNELS
