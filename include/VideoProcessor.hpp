#pragma once

#include <opencv2/opencv.hpp>
#include <string>
#include <vector>
#include <stdexcept>

/**
 * @class VideoProcessor
 * @brief Handles reading and writing of video streams using CPU (OpenCV/FFmpeg).
 * This simulates the I/O bottleneck in a typical pipeline before passing 
 * to heterogeneous processing elements (GPU kernels).
 */
class VideoProcessor {
public:
    VideoProcessor(const std::string& inputPath, const std::string& outputPath);
    ~VideoProcessor();

    // Fetches the next frame. Returns false if video ended.
    bool readFrame(cv::Mat& frame);

    // Writes the processed frame out to the video file.
    void writeFrame(const cv::Mat& frame);

    // Returns video properties
    double getFps() const;
    cv::Size getFrameSize() const;
    int getTotalFrames() const;

private:
    cv::VideoCapture m_cap;
    cv::VideoWriter m_writer;
    
    std::string m_inputPath;
    std::string m_outputPath;
    
    double m_fps;
    cv::Size m_frameSize;
    int m_totalFrames;
};
