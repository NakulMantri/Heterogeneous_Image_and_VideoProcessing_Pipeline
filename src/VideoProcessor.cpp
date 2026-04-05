#include "VideoProcessor.hpp"
#include <iostream>

VideoProcessor::VideoProcessor(const std::string& inputPath, const std::string& outputPath)
    : m_inputPath(inputPath), m_outputPath(outputPath) {
    
    m_cap.open(inputPath);
    if (!m_cap.isOpened()) {
        throw std::runtime_error("Failed to open input video stream: " + inputPath);
    }

    m_fps = m_cap.get(cv::CAP_PROP_FPS);
    m_frameSize = cv::Size((int)m_cap.get(cv::CAP_PROP_FRAME_WIDTH),
                           (int)m_cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    m_totalFrames = (int)m_cap.get(cv::CAP_PROP_FRAME_COUNT);

    // Initialize VideoWriter
    int fourcc = cv::VideoWriter::fourcc('m', 'p', '4', 'v');
    m_writer.open(outputPath, fourcc, m_fps, m_frameSize, true);
    if (!m_writer.isOpened()) {
        throw std::runtime_error("Failed to open output video stream: " + outputPath);
    }
}

VideoProcessor::~VideoProcessor() {
    if (m_cap.isOpened()) m_cap.release();
    if (m_writer.isOpened()) m_writer.release();
}

bool VideoProcessor::readFrame(cv::Mat& frame) {
    return m_cap.read(frame);
}

void VideoProcessor::writeFrame(const cv::Mat& frame) {
    if (!frame.empty()) {
        m_writer.write(frame);
    }
}

double VideoProcessor::getFps() const { return m_fps; }
cv::Size VideoProcessor::getFrameSize() const { return m_frameSize; }
int VideoProcessor::getTotalFrames() const { return m_totalFrames; }
