# VP Model 테스트 코드 기획서

작성일: 2026-03-17

---

## 1. 모델 분석 요약

### 네트워크 구조 (MobileNet 스타일)
| 레이어 | 종류 | 입력 크기 | 출력 크기 | Stride |
|--------|------|-----------|-----------|--------|
| Conv1  | Conv3x3 | 1×120×160 | 16×60×80  | 2 |
| DS1    | DW+PW   | 16×60×80  | 32×30×40  | 2 |
| DS2    | DW+PW   | 32×30×40  | 64×15×20  | 2 |
| DS3    | DW+PW   | 64×15×20  | 128×15×20 | 1 |
| DS4    | DW+PW   | 128×15×20 | 128×15×20 | 1 |
| GAP    | Global Avg Pool | 128×15×20 | 128 | - |
| FC1    | Linear+ReLU | 128 | 64 | - |
| FC2    | Linear      | 64  | 1  | - |

### 모델 입출력
- **입력**: `float[160 × 120]` — grayscale, 정규화 (0.0 ~ 1.0), CHW 포맷 (채널=1이므로 HW 동일)
- **출력**: `float pred_py` — **0.5 기준 offset** (모델은 FC2 Linear만 사용, 활성화 없음 → 이론상 범위 제한 없음)
  - **수평선 비율** = `0.5 + pred_py` (crop 내 정규화 y)
  - 중앙 부근 소실점이 많으면 pred_py가 작아서 (0.5 + pred_py)가 대략 0.2~0.8 구간으로 관측되며, 처리 예정 범위는 0.2~0.8
  - 값이 클수록 소실점이 아래, 작을수록 위
- **`forward_vp(const float* img_in, float* py_out)`** 호출 시그니처 확인

---

## 2. 디렉토리 구조

```
C언어 - 복사본/
├── src/                        # 테스트 입력 이미지 (사용자가 넣을 예정)
│   └── (*.jpg, *.png, *.bmp ...)
├── result/                     # 테스트 출력 결과
│   ├── result_<이미지명>.jpg   # 시각화 결과 이미지
│   └── result_<이미지명>.txt   # 소실점 좌표 텍스트
├── ieve_vp_model.h
├── ieve_vp_model.c
├── ieve_vp_weights.c
├── test_vp.cpp                 # 테스트 메인 코드 (작성 예정)
├── CMakeLists.txt              # 빌드 설정 (작성 예정)
└── PLAN_test_vp.md             # 본 기획서
```

---

## 3. 이미지 처리 파이프라인

```
[원본 이미지 (임의 해상도)]
        ↓
[Step 1] Grayscale 변환
        ↓
[Step 2] 640 × 360 으로 Resize (Letterbox 없이 직접 리사이즈)
        ↓
[Step 3] 중앙 360 × 270 Crop
         - x 시작: (640 - 360) / 2 = 140
         - y 시작: (360 - 270) / 2 = 45
         - ROI: Rect(140, 45, 360, 270)
        ↓
[Step 4] 160 × 120 으로 Resize (Nearest Neighbor 또는 Linear)
         - 360/160 = 2.25배 축소, 270/120 = 2.25배 축소 (정비율)
        ↓
[Step 5] 정규화: pixel / 255.0f → float[160×120] (HW 순서, row-major)
        ↓
[Step 6] forward_vp(vp_input, &pred_py) 추론 호출
        ↓
[pred_py] 모델 순수 출력 (offset, 범위 제한 없음)
        → 수평선 비율 = 0.5 + pred_py
        → 학습/데이터 특성상 소실점이 crop 중앙 부근이면 pred_py가 작아서
          (0.5 + pred_py)가 대략 0.2~0.8 구간으로 나오는 경우가 많음 (처리 예정 범위: 0.2~0.8)
```

---

## 4. 좌표 역변환 (결과 → 640×360 원본 좌표)

모델은 160×120 입력 기준으로 pred_py(y 비율)를 반환.
이를 640×360 원본 이미지의 픽셀 좌표로 변환:

```
// pred_py는 0.5 기준 offset 값
// 실제 crop 내 정규화 y = 0.5 + pred_py
float norm_y_in_crop = 0.5f + pred_py;

// crop 영역(360×270) 기준 y 픽셀 좌표:
float crop_y_abs = norm_y_in_crop * 270.0f;

// 640×360 원본 기준 y 픽셀 좌표 (crop y_offset = 45 더하기):
float result_y_in_640x360 = crop_y_abs + 45.0f;

// x 좌표는 소실점 특성상 이미지 중앙(x=320)으로 고정:
float result_x_in_640x360 = 320.0f;

// 상대 위치 (640×360 기준 정규화):
float rel_x = result_x_in_640x360 / 640.0f;  // = 0.500
float rel_y = result_y_in_640x360 / 360.0f;
```

---

## 5. 시각화 결과 이미지 (result_*.jpg)

640×360 컬러 이미지에 아래 내용을 그림:

| 항목 | 내용 |
|------|------|
| 배경 이미지 | 640×360 grayscale → BGR 변환 |
| 붉은 점선 수평선 | `pred_py` 위치에 빨간 점선 (`------ ------`) 전체 폭(0~639) |
| 소실점 마커 | 중앙(x=320) + pred_y 위치에 빨간 원형 점 (반지름 5px) |
| crop 영역 표시 | 파란 사각형으로 360×270 crop 영역 표시 (선택) |
| 텍스트 출력 | 좌상단에 `VP: py=0.XXX  pixel=(320, YYY)` 표시 |

### 붉은 점선 구현 방법
```cpp
// OpenCV에서 점선은 직접 segment로 그림
for (int x = 0; x < 640; x += 20) {
    cv::line(img, cv::Point(x, vp_y), cv::Point(x+10, vp_y),
             cv::Scalar(0, 0, 255), 2);  // BGR: 빨간색
}
```

---

## 6. 텍스트 결과 파일 (result_*.txt)

각 이미지마다 `result/result_<이미지명>.txt` 저장:

```
image: <이미지파일명>
pred_py_raw: 0.4823          // 모델 출력 원시값
vp_pixel_x: 320              // 640x360 기준 절대 픽셀 x
vp_pixel_y: 219              // 640x360 기준 절대 픽셀 y
vp_rel_x: 0.5000             // 640x360 기준 상대 위치 x (0.0~1.0)
vp_rel_y: 0.6083             // 640x360 기준 상대 위치 y (0.0~1.0)
```

---

## 7. 테스트 코드 주요 구조 (test_vp.cpp)

```cpp
// 의존성
#include <opencv2/opencv.hpp>
#include "vp_model.h"   // forward_vp 선언

// 처리 흐름
int main() {
    // 1. src/ 폴더에서 이미지 목록 수집 (glob)
    // 2. 각 이미지 루프:
    //    a. imread -> cvtColor(GRAY) -> resize(640,360)
    //    b. crop ROI(140, 45, 360, 270) -> resize(160,120)
    //    c. float 배열 정규화 (/ 255.0f)
    //    d. forward_vp() 호출
    //    e. 좌표 역변환
    //    f. 시각화 이미지 생성 & result/ 저장
    //    g. txt 결과 저장
    // 3. 전체 처리 완료 메시지 출력
}
```

---

## 8. 빌드 환경

- **컴파일러**: MSVC 또는 GCC/MinGW (Windows)
- **OpenCV**: 4.x (opencv4)
- **빌드 시스템**: CMakeLists.txt 제공
- **링크 대상**: `ieve_vp_model.c`, `ieve_vp_weights.c` 함께 컴파일

```cmake
cmake_minimum_required(VERSION 3.10)
project(test_vp)
find_package(OpenCV 4 REQUIRED)
add_executable(test_vp
    test_vp.cpp
    ieve_vp_model.c
    ieve_vp_weights.c
)
target_include_directories(test_vp PRIVATE ${OpenCV_INCLUDE_DIRS})
target_link_libraries(test_vp ${OpenCV_LIBS} m)
```

---

## 9. 미확인/확인 필요 사항

| 항목 | 현재 파악 | 확인 필요 |
|------|-----------|-----------|
| 모델 출력 의미 | pred_py = 수평선 y 비율 (사용법.txt 확인) | - |
| 입력 resize 방식 | Nearest Neighbor (사용법.txt 기준) | Linear도 허용 여부 |
| x 좌표 | 항상 중앙(x=320) 고정 여부 | 추후 x 출력 추가 가능성 확인 |
| crop 기준 해상도 | 640×360 → crop 360×270 | 동일 비율 확인 완료 (2.25x) |
| BUB_B 오타 | `ieve_vp_model.c:15` `BUB_B` (BUF_B 오타) | 기능 영향 없음, 그대로 사용 |

---

## 10. 작업 순서

- [ ] 1. `test_vp.cpp` 작성
- [ ] 2. `CMakeLists.txt` 작성
- [ ] 3. `src/` 폴더에 테스트 이미지 추가 (사용자)
- [ ] 4. 빌드 및 실행 확인
- [ ] 5. `result/` 폴더에서 출력 결과 검토
