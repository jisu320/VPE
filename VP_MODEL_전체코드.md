# VP Model 전체 코드 문서

작성일: 2026-03-17

---

## 파일 구성

```
C언어 - 복사본/
├── ieve_vp_model.h       # 모델 헤더 (정의 및 함수 선언)
├── ieve_vp_model.c       # 모델 추론 구현 (커널 함수 + forward_vp)
├── ieve_vp_weights.c     # 학습된 가중치 (별도 파일)
├── vp_model.h            # 헤더명 불일치 해결용 호환 래퍼
├── test_vp.cpp           # OpenCV4 기반 배치 테스트 메인
├── CMakeLists.txt        # 빌드 설정
├── src/                  # 입력 이미지 폴더
└── result/               # 결과 출력 폴더
```

---

## 처리 파이프라인

```
원본 이미지 (임의 해상도)
    │
    ▼ IMREAD_GRAYSCALE
    │
    ▼ Resize → 640 × 360
    │
    ▼ CenterCrop → 360 × 270   (x: 140~500, y: 45~315)
    │
    ▼ Resize → 160 × 120       (모델 입력 크기)
    │
    ▼ 정규화 → pixel / 255.0f  (float[160×120])
    │
    ▼ forward_vp(input, &pred_py)
    │
    ▼ 좌표 역변환
       norm_y = 0.5 + pred_py          (0.5 기준 offset 보정)
       vp_y   = norm_y × 270 + 45      (640×360 절대 좌표)
       vp_x   = 320                    (중앙 고정)
    │
    ▼ 결과 저장
       result/result_<name>.jpg        (시각화)
       result/result_<name>.txt        (좌표값)
```

---

## 1. ieve_vp_model.h

```c
#ifndef VP_MODEL_H
#define VP_MODEL_H

#ifdef __cplusplus
extern "C" {
#endif

#include <stdint.h>

/* ===== 입력 설정 (160x120 Gray) ===== */
#define IN_C  1
#define IN_H  120
#define IN_W  160

/* ===== 레이어별 출력 채널 구성 ===== */
#define C1_OUT  16
#define C2_OUT  32
#define C3_OUT  64
#define C4_OUT  128
#define C5_OUT  128

/* ===== 피처맵 크기 (Stride 적용 결과) ===== */
#define F1_H 60   /* Conv1 (Stride 2) */
#define F1_W 80
#define F2_H 30   /* DS1 (Stride 2)   */
#define F2_W 40
#define F3_H 15   /* DS2 (Stride 2)   */
#define F3_W 20
#define F4_H 15   /* DS3, DS4 (Stride 1) */
#define F4_W 20

/* ===== FC 레이어 ===== */
#define FC1_IN  128
#define FC1_OUT 64
#define FC2_OUT 1

/* 작업 버퍼 크기 (최대 텐서: 16x60x80) */
#define MAX_BUF_SIZE (C1_OUT * F1_H * F1_W)

/* 추론 메인 함수 */
void forward_vp(const float* img_in, float* py_out);

#ifdef __cplusplus
}
#endif

#endif
```

---

## 2. ieve_vp_model.c

```c
#include <math.h>
#include <string.h>
#include "vp_model.h"

/* 가중치 참조 (vp_weights.c에 정의됨) */
extern const float conv1_w[C1_OUT * 1 * 9], conv1_b[C1_OUT];
extern const float ds1_dw_w[16 * 9], ds1_dw_b[16], ds1_pw_w[32 * 16], ds1_pw_b[32];
extern const float ds2_dw_w[32 * 9], ds2_dw_b[32], ds2_pw_w[64 * 32], ds2_pw_b[64];
extern const float ds3_dw_w[64 * 9], ds3_dw_b[64], ds3_pw_w[128 * 64], ds3_pw_b[128];
extern const float ds4_dw_w[128 * 9], ds4_dw_b[128], ds4_pw_w[128 * 128], ds4_pw_b[128];
extern const float fc1_w[64 * 128], fc1_b[64], fc2_w[1 * 64], fc2_b[1];

/* 내부 정적 버퍼 (Stack 사용 최소화) */
static float BUF_A[MAX_BUF_SIZE];
static float BUB_B[MAX_BUF_SIZE];   /* 주의: BUF_B 오타 — 동작에는 영향 없음 */
static float VEC_A[128], VEC_B[64];

/* --- [최적화 커널 함수] --- */

void conv3x3_opt(const float* in, float* out, const float* w, const float* b,
                 int ic_n, int oc_n, int h, int w_n, int stride) {
    int oh_n = h / stride, ow_n = w_n / stride;
    for (int oc = 0; oc < oc_n; oc++) {
        float* p_out = &out[oc * oh_n * ow_n];
        for (int oh = 0; oh < oh_n; oh++) {
            for (int ow = 0; ow < ow_n; ow++) {
                float sum = b[oc];
                for (int ic = 0; ic < ic_n; ic++) {
                    for (int kh = 0; kh < 3; kh++) {
                        int ih = oh * stride - 1 + kh;
                        if (ih < 0 || ih >= h) continue;
                        for (int kw = 0; kw < 3; kw++) {
                            int iw = ow * stride - 1 + kw;
                            if (iw >= 0 && iw < w_n)
                                sum += in[ic * h * w_n + ih * w_n + iw]
                                     * w[oc * ic_n * 9 + ic * 9 + kh * 3 + kw];
                        }
                    }
                }
                *p_out++ = (sum > 0) ? sum : 0; // ReLU 내장
            }
        }
    }
}

void conv3x3_dw_opt(const float* in, float* out, const float* w, const float* b,
                    int c, int h, int w_n, int stride) {
    int oh_n = h / stride, ow_n = w_n / stride;
    for (int i = 0; i < c; i++) {
        float* p_out = &out[i * oh_n * ow_n];
        for (int oh = 0; oh < oh_n; oh++) {
            for (int ow = 0; ow < ow_n; ow++) {
                float sum = b[i];
                for (int kh = 0; kh < 3; kh++) {
                    int ih = oh * stride - 1 + kh;
                    if (ih < 0 || ih >= h) continue;
                    for (int kw = 0; kw < 3; kw++) {
                        int iw = ow * stride - 1 + kw;
                        if (iw >= 0 && iw < w_n)
                            sum += in[i * h * w_n + ih * w_n + iw]
                                 * w[i * 9 + kh * 3 + kw];
                    }
                }
                *p_out++ = (sum > 0) ? sum : 0; // ReLU 내장
            }
        }
    }
}

void conv1x1_pw_opt(const float* in, float* out, const float* w, const float* b,
                    int ic_n, int oc_n, int hw) {
    for (int oc = 0; oc < oc_n; oc++) {
        float* p_out = &out[oc * hw];
        float bias = b[oc];
        for (int i = 0; i < hw; i++) {
            float sum = bias;
            for (int ic = 0; ic < ic_n; ic++) sum += in[ic * hw + i] * w[oc * ic_n + ic];
            *p_out++ = (sum > 0) ? sum : 0; // ReLU 내장
        }
    }
}

void gap_opt(const float* in, float* out, int c, int hw) {
    for (int i = 0; i < c; i++) {
        float sum = 0;
        for (int j = 0; j < hw; j++) sum += in[i * hw + j];
        out[i] = sum / (float)hw;
    }
}

void linear_opt(const float* in, float* out, const float* w, const float* b,
                int in_f, int out_f, int use_relu) {
    for (int i = 0; i < out_f; i++) {
        float sum = b[i];
        for (int j = 0; j < in_f; j++) sum += in[j] * w[i * in_f + j];
        out[i] = use_relu ? ((sum > 0) ? sum : 0) : sum;
    }
}

/* --- [추론 메인 로직] --- */
void forward_vp(const float* img_in, float* py_out) {
    conv3x3_opt    (img_in, BUF_A, conv1_w,  conv1_b,  1,   16,  120, 160, 2);
    conv3x3_dw_opt (BUF_A,  BUB_B, ds1_dw_w, ds1_dw_b, 16,   60,  80, 2);
    conv1x1_pw_opt (BUB_B,  BUF_A, ds1_pw_w, ds1_pw_b, 16,   32,  30 * 40);
    conv3x3_dw_opt (BUF_A,  BUB_B, ds2_dw_w, ds2_dw_b, 32,   30,  40, 2);
    conv1x1_pw_opt (BUB_B,  BUF_A, ds2_pw_w, ds2_pw_b, 32,   64,  15 * 20);
    conv3x3_dw_opt (BUF_A,  BUB_B, ds3_dw_w, ds3_dw_b, 64,   15,  20, 1);
    conv1x1_pw_opt (BUB_B,  BUF_A, ds3_pw_w, ds3_pw_b, 64,  128,  15 * 20);
    conv3x3_dw_opt (BUF_A,  BUB_B, ds4_dw_w, ds4_dw_b, 128,  15,  20, 1);
    conv1x1_pw_opt (BUB_B,  BUF_A, ds4_pw_w, ds4_pw_b, 128, 128,  15 * 20);
    gap_opt        (BUF_A,  VEC_A, 128, 15 * 20);
    linear_opt     (VEC_A,  VEC_B, fc1_w, fc1_b, 128, 64, 1);
    linear_opt     (VEC_B,  py_out, fc2_w, fc2_b, 64,  1, 0);
}
```

---

## 3. vp_model.h (호환 래퍼)

> `ieve_vp_model.c` 내부에서 `#include "vp_model.h"` 를 사용하므로
> 헤더 파일명 불일치를 해결하기 위한 래퍼.

```c
/* ieve_vp_model.c 가 #include "vp_model.h" 를 사용하므로 호환성 래퍼 */
#include "ieve_vp_model.h"
```

---

## 4. test_vp.cpp

```cpp
/**
 * test_vp.cpp
 * VP(Vanishing Point) 모델 배치 테스트
 *
 * 처리 파이프라인:
 *   원본 → Grayscale → Resize(640×360) → CenterCrop(360×270)
 *        → Resize(160×120) → /255.0f → forward_vp() → pred_py(0.5 offset)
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

extern "C" {
#include "ieve_vp_model.h"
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

/* ===== 유틸: 640×360 이미지에 붉은 점선 수평선 그리기 ===== */
static void drawDashedHLine(cv::Mat& img, int y,
                             cv::Scalar color   = cv::Scalar(0, 0, 255),
                             int thickness = 2,
                             int dash_len  = 12,
                             int gap_len   = 8) {
    if (y < 0 || y >= img.rows) return;
    for (int x = 0; x < img.cols; x += dash_len + gap_len) {
        int x2 = std::min(x + dash_len - 1, img.cols - 1);
        cv::line(img, cv::Point(x, y), cv::Point(x2, y), color, thickness);
    }
}

/* ===== 메인 ===== */
int main(int argc, char* argv[]) {

    /* 실행 위치 기준 상대 경로 사용 (exe를 프로젝트 폴더에서 실행 가정) */
    const std::string src_dir    = "src";
    const std::string result_dir = "result";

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

        /* ---- Step 6: 추론 ---- */
        float pred_py = 0.0f;
        forward_vp(vp_input, &pred_py);

        /* ---- Step 7: 좌표 역변환 ----
         *  pred_py : 0.5 기준 offset
         *  실제 정규화 y (crop 내) = 0.5 + pred_py
         *  640×360 기준 절대 y    = norm_y * CROP_H + CROP_Y
         */
        float norm_y_in_crop = 0.5f + pred_py;
        /* 범위 클램프 */
        if (norm_y_in_crop < 0.0f) norm_y_in_crop = 0.0f;
        if (norm_y_in_crop > 1.0f) norm_y_in_crop = 1.0f;

        float vp_y_f = norm_y_in_crop * (float)CROP_H + (float)CROP_Y;
        int   vp_y   = (int)(vp_y_f + 0.5f);
        int   vp_x   = DST_W / 2;                 // 중앙 320

        /* 640×360 기준 상대 위치 */
        float rel_x = (float)vp_x / (float)DST_W;
        float rel_y = (float)vp_y / (float)DST_H;

        std::printf("[%s]  pred_py_offset=% .4f  VP=(%3d, %3d)  rel=(%.4f, %.4f)\n",
                    stem.c_str(), pred_py, vp_x, vp_y, rel_x, rel_y);

        /* ---- 시각화 ---- */
        cv::Mat color_img;
        cv::cvtColor(resized_640, color_img, cv::COLOR_GRAY2BGR);

        /* crop 영역 파란 사각형 */
        cv::rectangle(color_img, crop_roi, cv::Scalar(255, 120, 0), 1, cv::LINE_AA);

        /* 붉은 점선 수평선 */
        drawDashedHLine(color_img, vp_y);

        /* 소실점 마커 (흰 테두리 + 빨간 점) */
        cv::circle(color_img, cv::Point(vp_x, vp_y), 8,  cv::Scalar(255, 255, 255), 2);
        cv::circle(color_img, cv::Point(vp_x, vp_y), 5,  cv::Scalar(0, 0, 255), -1);

        /* 텍스트 (그림자 + 본문) */
        char text[128];
        std::snprintf(text, sizeof(text),
                      "VP: offset=%.4f  pixel=(%d, %d)  rel=(%.3f, %.3f)",
                      pred_py, vp_x, vp_y, rel_x, rel_y);
        cv::putText(color_img, text, cv::Point(10, 30),
                    cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 0, 0), 3);
        cv::putText(color_img, text, cv::Point(10, 30),
                    cv::FONT_HERSHEY_SIMPLEX, 0.55, cv::Scalar(0, 255, 255), 1);

        /* ---- 결과 이미지 저장 ---- */
        std::string out_img = result_dir + "/result_" + stem + ".jpg";
        cv::imwrite(out_img, color_img);

        /* ---- 결과 TXT 저장 ---- */
        std::string out_txt = result_dir + "/result_" + stem + ".txt";
        std::ofstream ofs(out_txt);
        ofs << "image        : " << stem << "\n"
            << "pred_py_offset: " << pred_py       << "\n"
            << "vp_pixel_x   : " << vp_x           << "\n"
            << "vp_pixel_y   : " << vp_y           << "\n"
            << "vp_rel_x     : " << rel_x          << "\n"
            << "vp_rel_y     : " << rel_y          << "\n";
        ofs.close();

        ++success;
    }

    std::printf("\n[DONE] %d / %zu 개 처리 완료. 결과: result/ 폴더\n",
                success, files.size());
    return 0;
}
```

---

## 5. CMakeLists.txt

```cmake
cmake_minimum_required(VERSION 3.10)
project(test_vp C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)

# Release 빌드 기본값
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# OpenCV 4 탐색
find_package(OpenCV 4 REQUIRED)
message(STATUS "OpenCV version: ${OpenCV_VERSION}")
message(STATUS "OpenCV include: ${OpenCV_INCLUDE_DIRS}")

# 실행 파일
add_executable(test_vp
    test_vp.cpp
    ieve_vp_model.c
    ieve_vp_weights.c
)

target_include_directories(test_vp PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}   # vp_model.h 래퍼 위치
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(test_vp
    ${OpenCV_LIBS}
    m          # math (Linux/GCC 필요, MSVC는 무시됨)
)

# MSVC: 경고 수준 설정 / 4305(double→float 잘림) 억제
if(MSVC)
    target_compile_options(test_vp PRIVATE /W3 /wd4305 /wd4244)
endif()

# 빌드 후 src/, result/ 폴더를 exe 옆에 생성
add_custom_command(TARGET test_vp POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_vp>/src"
    COMMAND ${CMAKE_COMMAND} -E make_directory
        "$<TARGET_FILE_DIR:test_vp>/result"
    COMMENT "src/ result/ 폴더 생성"
)
```

---

## 6. 결과 파일 형식

### result_\<이미지명\>.jpg
640×360 컬러 이미지에 아래 내용 포함:
- **파란 사각형**: crop 영역 (x:140~500, y:45~315)
- **붉은 점선 수평선**: 소실점 y 위치 전체 폭
- **빨간 원형 마커 + 흰 테두리**: 소실점 위치 (x=320, y=vp_y)
- **좌상단 텍스트**: `VP: offset=X.XXXX  pixel=(320, YYY)  rel=(0.500, Z.ZZZ)`

### result_\<이미지명\>.txt
```
image        : <파일명>
pred_py_offset: <모델 출력 raw 값>
vp_pixel_x   : 320
vp_pixel_y   : <640×360 기준 절대 y>
vp_rel_x     : 0.5000
vp_rel_y     : <640×360 기준 상대 y>
```

---

## 7. 빌드 및 실행

```bash
# 프로젝트 폴더에서
mkdir build && cd build
cmake ..
cmake --build . --config Release

# src/ 에 이미지 배치 후 실행
# (exe 위치에서 실행해야 src/, result/ 상대경로 동작)
./test_vp        # Linux / Mac
.\test_vp.exe    # Windows (build/Release/ 또는 build/)
```

---

## 8. 좌표 변환 요약

| 단계 | 수식 | 예시 (pred_py = +0.05) |
|------|------|------------------------|
| offset 보정 | `norm_y = 0.5 + pred_py` | `0.55` |
| crop 내 픽셀 y | `crop_y = norm_y × 270` | `148.5` |
| 640×360 절대 y | `vp_y = crop_y + 45` | `193` |
| 640×360 상대 y | `rel_y = vp_y / 360` | `0.536` |
| 640×360 상대 x | `rel_x = 320 / 640` | `0.500` (고정) |
