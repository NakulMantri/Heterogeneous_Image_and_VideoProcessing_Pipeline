#pragma once

#include <opencv2/opencv.hpp>
#include <string>
#include <vector>

#ifdef USE_LIBTORCH_INFERENCE
#include <torch/script.h> // LibTorch C++ API
#else
#include <opencv2/dnn.hpp> // Fallback OpenCV DNN PyTorch (ONNX)
#endif

class InferenceEngine {
public:
    /**
     * @brief Initializes the inference engine with the given PyTorch model.
     * @param modelPath Path to the TorchScript model (.pt) or ONNX model (.onnx).
     */
    InferenceEngine(const std::string& modelPath);

    /**
     * @brief Runs computer vision inference on the processed frame.
     * @param frame Pre-processed frame from the GPU pipeline.
     * @return String describing the inference result (e.g., class label or bounding box info).
     */
    std::string runInference(const cv::Mat& frame);

private:
#ifdef USE_LIBTORCH_INFERENCE
    torch::jit::script::Module m_module;
    torch::Device m_device;
#else
    cv::dnn::Net m_net;
#endif

    // Preprocessing utility specific to the model (e.g. ResNet normalization)
    cv::Mat preprocess(const cv::Mat& frame);
};
