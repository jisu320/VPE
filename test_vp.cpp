/**
 * test_vp.cpp
 * VP(Vanishing Point) 모델 배치 테스트
 *
 * 처리 파이프라인:
 *   원본 → Grayscale → Resize(640×360) → CenterCrop(360×270)
 *        → Resize(160×120) → /255.0f → IeveVPE_forward_vp() → pred_py
 *        → 좌표 역변환 → 시각화/저장
 *
 * 의존성: OpenCV 4.x
 * 빌드:   CMakeLists.txt 참조
 */

#include <opencv2/opencv.hpp>
#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <cstdio>
#include <algorithm>
#include <filesystem>

extern "C" {
#include "ieve_vpe_model.h"
}

/* ===== 상수 ===== */
static const int DST_W  = 640;
static const int DST_H  = 360;
static const int CROP_W = 360;
static const int CROP_H = 270;
static const int CROP_X = (DST_W - CROP_W) / 2;  // 140
static const int CROP_Y = (DST_H - CROP_H) / 2;  // 45

/* ===== 유틸: 파일 경로에서 확장자 없는 이름 추출 ===== */
static std::string getStem(const std::string& path) {
    size_t slash = path.find_last_of("/\\");
    std::string fname = (slash == std::string::npos) ? path : path.substr(slash + 1);
    size_t dot = fname.find_last_of('.');
    return (dot == std::string::npos) ? fname : fname.substr(0, dot);
}

/* ===== 유틸: 붉은 점선 수평선 그리기 (Python draw_dashed_hline 동일) ===== */
static void drawDashedHLine(cv::Mat& img, int y,
                             cv::Scalar color   = cv::Scalar(0, 0, 255),
                             int thickness = 2,
                             int dash_len  = 12,
                             int gap_len   = 8) {
    if (y < 0 || y >= img.rows) return;
    for (int x = 0; x < img.cols; x += dash_len + gap_len) {
        int x2 = std::min(x + dash_len, img.cols);
        cv::line(img, cv::Point(x, y), cv::Point(x2, y), color, thickness);
    }
}

/* ===== 메인 ===== */
int main(int argc, char* argv[]) {

    const std::string src_dir    = "src";
    const std::string result_dir = "result";

    /* --- 이미지 목록 수집 --- */
    std::vector<cv::String> files;
    for (const auto& ext : {"*.jpg", "*.jpeg", "*.png", "*.bmp"}) {
        std::vector<cv::String> tmp;
        cv::glob(src_dir + "/" + ext, tmp, false);
        files.insert(files.end(), tmp.begin(), tmp.end());
    }
    std::sort(files.begin(), files.end());

    if (files.empty()) {
        std::cerr << "[ERROR] src/ 폴더에 이미지가 없습니다." << std::endl;
        return -1;
    }
    std::cout << "[INFO] 이미지 " << files.size() << "개 발견." << std::endl;

    std::filesystem::create_directories(result_dir);

    /* 모델 입력 버퍼 (정적 할당) */
    static float vp_input[IN_W * IN_H];  // 160×120

    int success = 0;
    for (const auto& fpath : files) {

        const std::string stem = getStem(std::string(fpath));

        /* ---- Step 1: Grayscale 읽기 ---- */
        cv::Mat gray = cv::imread(fpath, cv::IMREAD_GRAYSCALE);
        if (gray.empty()) {
            std::cerr << "[WARN] 읽기 실패: " << fpath << std::endl;
            continue;
        }

        /* ---- Step 2: 640×360 Resize ---- */
        cv::Mat resized_640;
        cv::resize(gray, resized_640, cv::Size(DST_W, DST_H), 0, 0, cv::INTER_LINEAR);

        /* ---- Step 3: 중앙 360×270 Crop ---- */
        cv::Rect crop_roi(CROP_X, CROP_Y, CROP_W, CROP_H);
        cv::Mat cropped = resized_640(crop_roi);

        /* ---- Step 4: 160×120 Resize (모델 입력 크기) ---- */
        cv::Mat model_mat;
        cv::resize(cropped, model_mat, cv::Size(IN_W, IN_H), 0, 0, cv::INTER_LINEAR);

        /* ---- Step 5: 정규화 float 배열 변환 ---- */
        for (int r = 0; r < IN_H; r++) {
            const uchar* row = model_mat.ptr<uchar>(r);
            for (int c = 0; c < IN_W; c++) {
                vp_input[r * IN_W + c] = row[c] / 255.0f;
            }
        }

        /* ---- Step 6: 추론 (VPE 내부에서 +0.5 적용 → pred_py는 수평선 비율) ---- */
        float pred_py = 0.0f;
        IeveVPE_forward_vp(vp_input, &pred_py);

        /* Python 모델의 raw offset (pred_py_offset = pred_py - 0.5) */
        float pred_py_offset = pred_py - 0.5f;

        /* ---- Step 7: 좌표 역변환 (Python 동일) ----
         *  norm_y  = pred_py  (= 0.5 + raw_offset, VPE가 이미 비율로 출력)
         *  vp_y_f  = norm_y * CROP_H + CROP_Y
         */
        float norm_y = pred_py;
        if (norm_y < 0.0f) norm_y = 0.0f;
        if (norm_y > 1.0f) norm_y = 1.0f;

        float vp_y_f = norm_y * (float)CROP_H + (float)CROP_Y;
        int   vp_y   = (int)(vp_y_f + 0.5f);  // round (Python int(round(...)) 동일)
        int   vp_x   = DST_W / 2;              // 320

        float rel_x = (float)vp_x / (float)DST_W;
        float rel_y = (float)vp_y / (float)DST_H;

        /* 콘솔 출력 (Python 동일 형식) */
        std::printf("[%s]  pred_py_offset=% .4f  VP=(%3d, %3d)  rel=(%.4f, %.4f)\n",
                    stem.c_str(), pred_py_offset, vp_x, vp_y, rel_x, rel_y);

        /* ---- 시각화 (Python 동일) ---- */
        cv::Mat color_img;
        cv::cvtColor(resized_640, color_img, cv::COLOR_GRAY2BGR);

        /* crop 영역 파란 사각형 */
        cv::rectangle(color_img, crop_roi, cv::Scalar(255, 120, 0), 1, cv::LINE_AA);

        /* 붉은 점선 수평선 */
        drawDashedHLine(color_img, vp_y);

        /* 소실점 마커 (흰 테두리 + 빨간 점) */
        cv::circle(color_img, cv::Point(vp_x, vp_y), 8, cv::Scalar(255, 255, 255), 2);
        cv::circle(color_img, cv::Point(vp_x, vp_y), 5, cv::Scalar(0, 0, 255), -1);

        /* 텍스트 (Python 동일 형식/위치) */
        char text[128];
        std::snprintf(text, sizeof(text),
                      "VP: offset=%.4f  pixel=(%d, %d)  rel=(%.3f, %.3f)",
                      pred_py_offset, vp_x, vp_y, rel_x, rel_y);
        cv::putText(color_img, text, cv::Point(10, 30),
                    cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 0, 0), 3);
        cv::putText(color_img, text, cv::Point(10, 30),
                    cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 255, 255), 1);

        cv::imshow("VP Result", color_img);
        cv::waitKey(500);

        /* ---- 결과 이미지 저장 (Python 동일: result_<stem>.jpg) ---- */
        std::string out_img = result_dir + "/result_" + stem + ".jpg";
        cv::imwrite(out_img, color_img);

        /* ---- 결과 txt 저장 (Python 동일: 이미지별 개별 파일) ---- */
        std::string out_txt = result_dir + "/result_" + stem + ".txt";
        std::ofstream ofs(out_txt);
        ofs << "image         : " << stem            << "\n"
            << "pred_py_offset: " << pred_py_offset  << "\n"
            << "vp_pixel_x    : " << vp_x            << "\n"
            << "vp_pixel_y    : " << vp_y            << "\n"
            << "vp_rel_x      : " << rel_x           << "\n"
            << "vp_rel_y      : " << rel_y           << "\n";
        ofs.close();

        ++success;
    }

    cv::destroyAllWindows();
    std::printf("\n[DONE] %d / %zu 개 처리 완료. 결과: %s/\n",
                success, files.size(), result_dir.c_str());
    return 0;
}
