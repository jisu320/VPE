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
static float BUB_B[MAX_BUF_SIZE];
static float VEC_A[128], VEC_B[64];

/* --- [최적화 커널 함수] --- */

void conv3x3_opt(const float* in, float* out, const float* w, const float* b, int ic_n, int oc_n, int h, int w_n, int stride) {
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
                                sum += in[ic * h * w_n + ih * w_n + iw] * w[oc * ic_n * 9 + ic * 9 + kh * 3 + kw];
                        }
                    }
                }
                *p_out++ = (sum > 0) ? sum : 0; // ReLU 내장
            }
        }
    }
}

void conv3x3_dw_opt(const float* in, float* out, const float* w, const float* b, int c, int h, int w_n, int stride) {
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
                            sum += in[i * h * w_n + ih * w_n + iw] * w[i * 9 + kh * 3 + kw];
                    }
                }
                *p_out++ = (sum > 0) ? sum : 0; // ReLU 내장
            }
        }
    }
}

void conv1x1_pw_opt(const float* in, float* out, const float* w, const float* b, int ic_n, int oc_n, int hw) {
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

void linear_opt(const float* in, float* out, const float* w, const float* b, int in_f, int out_f, int use_relu) {
    for (int i = 0; i < out_f; i++) {
        float sum = b[i];
        for (int j = 0; j < in_f; j++) sum += in[j] * w[i * in_f + j];
        out[i] = use_relu ? ((sum > 0) ? sum : 0) : sum;
    }
}

/* --- [추론 메인 로직] --- */
void forward_vp(const float* img_in, float* py_out) {
    conv3x3_opt(img_in, BUF_A, conv1_w, conv1_b, 1, 16, 120, 160, 2);
    conv3x3_dw_opt(BUF_A, BUB_B, ds1_dw_w, ds1_dw_b, 16, 60, 80, 2);
    conv1x1_pw_opt(BUB_B, BUF_A, ds1_pw_w, ds1_pw_b, 16, 32, 30 * 40);
    conv3x3_dw_opt(BUF_A, BUB_B, ds2_dw_w, ds2_dw_b, 32, 30, 40, 2);
    conv1x1_pw_opt(BUB_B, BUF_A, ds2_pw_w, ds2_pw_b, 32, 64, 15 * 20);
    conv3x3_dw_opt(BUF_A, BUB_B, ds3_dw_w, ds3_dw_b, 64, 15, 20, 1);
    conv1x1_pw_opt(BUB_B, BUF_A, ds3_pw_w, ds3_pw_b, 64, 128, 15 * 20);
    conv3x3_dw_opt(BUF_A, BUB_B, ds4_dw_w, ds4_dw_b, 128, 15, 20, 1);
    conv1x1_pw_opt(BUB_B, BUF_A, ds4_pw_w, ds4_pw_b, 128, 128, 15 * 20);
    gap_opt(BUF_A, VEC_A, 128, 15 * 20);
    linear_opt(VEC_A, VEC_B, fc1_w, fc1_b, 128, 64, 1);
    linear_opt(VEC_B, py_out, fc2_w, fc2_b, 64, 1, 0);
}