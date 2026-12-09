#include <iostream>
#include <memory>
#include <opencv2/opencv.hpp>

#include "models/rfdetr_model.hpp"
#include "utils/config.hpp"

int main(int argc, char** argv) {
    std::string configPath = "config/default.yaml";
    if (argc > 1) {
        configPath = argv[1];
    } else {
        std::cerr << "No config path specified. Falling back to " << configPath << "\n";
    }

    AppConfig config;

    try {
        config = loadConfig(configPath);
    } catch (const std::exception& e) {
        std::cerr << "Failed to load config: " << e.what() << "\n";
        return 1;
    }

    std::unique_ptr<RFDETRModel> detector;
    try {
        detector = std::make_unique<RFDETRModel>(config.model);
    } catch (const std::exception& e) {
        std::cerr << "Failed to initialize RF-DETR Model: " << e.what() << "\n";
        return 1;
    }

    cv::VideoCapture source(config.input_source);
    if (!source.isOpened()) {
        std::cerr << "Failed to open input source: " << config.input_source << "\n";
        return 1;
    }
    cv::Mat frame;
    const std::vector<std::string>& classNames = detector->classNames();
    std::vector<Detection> detections;

    while (true) {
        if (!source.read(frame)) {
            // End of the video: rewind and try once more so the clip loops. A second failure
            // means the source is unreadable, not just finished.
            source.set(cv::CAP_PROP_POS_FRAMES, 0);
            if (!source.read(frame)) {
                std::cerr << "Failed to read a frame from " << config.input_source << "\n";
                return 1;
            }
        }
        try {
            detections = detector->detect(frame);
        } catch (const std::exception& e) {
            std::cerr << "Detection failed: " << e.what() << "\n";
            return 1;
        }
        if (config.enable_profiling) detector->metrics().print(std::cout);
        for (const auto& d : detections) {
            cv::Rect2f box(cv::Point2f(d.box.x1, d.box.y1), cv::Point2f(d.box.x2, d.box.y2));
            cv::rectangle(frame, box, {0, 255, 0}, 2);
            cv::putText(frame, classNames[d.class_id] + " " + std::to_string(d.confidence),
                        box.tl(), cv::FONT_HERSHEY_SIMPLEX, 0.5, {0, 255, 0}, 1);
        }
        cv::imshow("detections", frame);
        if (cv::waitKey(1) == 'q') break;
    }
    return 0;
}