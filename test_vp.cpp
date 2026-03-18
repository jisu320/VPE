/**
 * test_vp.cpp
 * VP(Vanishing Point) 모델 배치 테스트
 *
 * 처리 파이프라인:
 *   원본 → Grayscale → Resize(640×360) → CenterCrop(360×270)
 *        → Resize(160×120) → /255.0f → IeveVPE_forward_vp() → pred_py(수평선 비율)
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
static const int DST_W  = 640;   // resize 목표 너비
static const int DST_H  = 360;   // resize 목표 높이
static const int CROP_W = 360;   // crop 너비
static const int CROP_H = 270;   // crop 높이
static const int CROP_X = (DST_W - CROP_W) / 2;  // 140
static const int CROP_Y = (DST_H - CROP_H) / 2;  // 45

/* ===== 유틸: 파일 경로에서 확장자 없는 이름 추출 ===== */
static std::string getStem(const std::string& path) {
    size_t slash = path.find_last_of("/\\");
    std::string fname = (slash == std::string::npos) ? path : path.substr(slash + 1);
    size_t dot = fname.find_last_of('.');
    return (dot == std::string::npos) ? fname : fname.substr(0, dot);
}

/* ===== 메인 ===== */
int main(int argc, char* argv[]) {

    /* 실행 위치 기준 상대 경로 사용 (exe를 프로젝트 폴더에서 실행 가정) */
    const std::string src_dir    = "src";
    const std::string result_dir = "result";
    const std::string result_file = result_dir + "/result.txt";

    /* --- 이미지 목록 수집 --- */
    std::vector<cv::String> files;
    for (const auto& ext : {"*.jpg", "*.jpeg", "*.png", "*.bmp"}) {
        std::vector<cv::String> tmp;
        cv::glob(src_dir + "/" + ext, tmp, false);
        files.insert(files.end(), tmp.begin(), tmp.end());
    }

    if (files.empty()) {
        std::cerr << "[ERROR] src/ 폴더에 이미지가 없습니다." << std::endl;
        return -1;
    }
    std::cout << "[INFO] 이미지 " << files.size() << "개 발견." << std::endl;

    /* 결과 한 파일로 저장 (result/ 없으면 생성) */
    std::filesystem::create_directories(result_dir);
    std::ofstream result_out(result_file);
    if (!result_out.is_open()) {
        std::cerr << "[ERROR] 결과 파일 열기 실패: " << result_file << std::endl;
        return -1;
    }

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
        cv::Mat cropped = resized_640(crop_roi);  // 참조 (복사 아님)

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

        /* ---- Step 6: 추론 (VPE는 출력에 이미 +0.5 적용되어 비율로 나옴) ---- */
        float pred_py = 0.0f;
        IeveVPE_forward_vp(vp_input, &pred_py);

        /* ---- Step 7: 좌표 역변환 ----
         *  pred_py : crop 내 수평선 정규화 y 비율 (0~1, VPE가 이미 비율로 출력)
         *  640×360 기준 절대 y = norm_y * CROP_H + CROP_Y
         */
        float norm_y_in_crop = pred_py;
        /* 범위 클램프 */
        if (norm_y_in_crop < 0.0f) norm_y_in_crop = 0.0f;
        if (norm_y_in_crop > 1.0f) norm_y_in_crop = 1.0f;

        float vp_y_f = norm_y_in_crop * (float)CROP_H + (float)CROP_Y;
        int   vp_y   = (int)(vp_y_f + 0.0);
        int   vp_x   = DST_W / 2;                 // 중앙 320

        /* 640×360 기준 상대 위치 */
        float rel_x = (float)vp_x / (float)DST_W;
        float rel_y = (float)vp_y / (float)DST_H;

        std::printf("[%s]  pred_py(ratio)=%.4f  VP=(%3d, %3d)  rel=(%.4f, %.4f)\n",
                    stem.c_str(), pred_py, vp_x, vp_y, rel_x, rel_y);

        /* ---- 결과를 하나의 파일에 추가 ---- */
        result_out << "image            : " << stem << "\n"
                   << "model_output_raw : " << pred_py    << "   # IeveVPE_forward_vp() 출력 (수평선 비율)\n"
                   << "pred_py_ratio    : " << pred_py    << "\n"
                   << "vp_pixel_x       : " << vp_x        << "\n"
                   << "vp_pixel_y       : " << vp_y        << "\n"
                   << "vp_rel_x         : " << rel_x      << "\n"
                   << "vp_rel_y         : " << rel_y      << "\n"
                   << "---\n";

        ++success;
    }

    result_out.close();
    std::printf("\n[DONE] %d / %zu 개 처리 완료. 결과: %s\n",
                success, files.size(), result_file.c_str());
    return 0;
}
