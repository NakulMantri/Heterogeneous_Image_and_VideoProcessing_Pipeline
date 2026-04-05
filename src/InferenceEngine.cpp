#include "InferenceEngine.hpp"
#include <iostream>

#ifdef USE_LIBTORCH_INFERENCE

InferenceEngine::InferenceEngine(const std::string& modelPath) 
    : m_device(torch::kCPU) {
    try {
        if (torch::cuda::is_available()) {
            std::cout << "CUDA is available! Running LibTorch on GPU." << std::endl;
            m_device = torch::Device(torch::kCUDA);
        } else {
            std::cout << "CUDA is not available. Running LibTorch on CPU." << std::endl;
        }

        m_module = torch::jit::load(modelPath);
        m_module.to(m_device);
        m_module.eval();
    } catch (const c10::Error& e) {
        std::cerr << "Error loading the LibTorch model: " << e.what() << std::endl;
        throw;
    }
}

cv::Mat InferenceEngine::preprocess(const cv::Mat& frame) {
    cv::Mat resized;
    cv::resize(frame, resized, cv::Size(224, 224));
    resized.convertTo(resized, CV_32FC3, 1.0f / 255.0f);
    return resized;
}

std::string InferenceEngine::runInference(const cv::Mat& frame) {
    cv::Mat processedFrame = preprocess(frame);
    
    // Convert cv::Mat to torch::Tensor
    torch::Tensor tensor_image = torch::from_blob(
        processedFrame.data, 
        {1, processedFrame.rows, processedFrame.cols, 3}, 
        torch::kFloat32
    );
    tensor_image = tensor_image.permute({0, 3, 1, 2}); // HWC to CHW
    tensor_image = tensor_image.to(m_device);

    std::vector<torch::jit::IValue> inputs;
    inputs.push_back(tensor_image);

    // Run inference
    torch::Tensor output = m_module.forward(inputs).toTensor();
    
    auto max_result = output.max(1, true);
    auto max_index = std::get<1>(max_result).item<int>();

    return "Class ID " + std::to_string(max_index);
}

#else

// ------------- OPEN CV DNN FALLBACK (Mac Compatible) -------------

InferenceEngine::InferenceEngine(const std::string& modelPath) {
    try {
        m_net = cv::dnn::readNetFromONNX(modelPath);
        m_net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
        m_net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU); // Or OPENCL/METAL if compiled
        std::cout << "Loaded ONNX model using OpenCV DNN backend." << std::endl;
    } catch (const cv::Exception& e) {
        std::cerr << "Error loading ONNX model for CPU inference: " << e.what() << std::endl;
    }
}

cv::Mat InferenceEngine::preprocess(const cv::Mat& frame) {
    // DNN blobFromImage handles resize, mean subtraction, channel swap
    cv::Mat blob;
    cv::dnn::blobFromImage(frame, blob, 1.0 / 255.0, cv::Size(224, 224), 
                           cv::Scalar(0.485, 0.456, 0.406), true, false);
    return blob;
}

std::string InferenceEngine::runInference(const cv::Mat& frame) {
    cv::Mat blob = preprocess(frame);
    m_net.setInput(blob);
    cv::Mat output = m_net.forward();

    cv::Point classIdPoint;
    double confidence;
    cv::minMaxLoc(output, nullptr, &confidence, nullptr, &classIdPoint);

    return "Class ID " + std::to_string(classIdPoint.x) + " (Conf: " + std::to_string(confidence) + ")";
}

#endif
