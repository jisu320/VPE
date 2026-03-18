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
void IeveVPE_forward_vp(const float* img_in, float* py_out);

#ifdef __cplusplus
}
#endif

#endif