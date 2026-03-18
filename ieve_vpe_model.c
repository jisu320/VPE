#include <math.h>
#include <string.h>
#include "ieve_vpe_model.h"
#include "ieve_vpe_weights.h"

/* 내부 정적 버퍼 */
static float BUF_A[MAX_BUF_SIZE];
static float BUF_B[MAX_BUF_SIZE];
static float VEC_A[64], VEC_B[32];

/* --- [연산 커널 함수: 메인 함수보다 위에 위치해야 함] --- */

void conv3x3_opt(const float* in, float* out, const float* w, const float* b, int ic_n, int oc_n, int h, int w_n, int stride) {
    int oh_n = h / stride, ow_n = w_n / stride;
    int oc, oh, ow, ic, kh, kw;
    for (oc = 0; oc < oc_n; oc++) {
        const float* w_oc = &w[oc * ic_n * 9];
        float bias = b[oc];
        float* p_out = &out[oc * oh_n * ow_n];
        for (oh = 0; oh < oh_n; oh++) {
            int ih_base = oh * stride - 1;
            for (ow = 0; ow < ow_n; ow++) {
                int iw_base = ow * stride - 1;
                float sum = bias;
                for (ic = 0; ic < ic_n; ic++) {
                    const float* in_ic = &in[ic * h * w_n];
                    const float* w_ic = &w_oc[ic * 9];
                    for (kh = 0; kh < 3; kh++) {
                        int ih = ih_base + kh;
                        if (ih >= 0 && ih < h) {
                            const float* in_row = &in_ic[ih * w_n];
                            for (kw = 0; kw < 3; kw++) {
                                int iw = iw_base + kw;
                                if (iw >= 0 && iw < w_n) {
                                    sum += in_row[iw] * w_ic[kh * 3 + kw];
                                }
                            }
                        }
                    }
                }
                *p_out++ = (sum > 0.0f) ? sum : 0.0f;
            }
        }
    }
}

void conv3x3_dw_opt(const float* in, float* out, const float* w, const float* b, int c, int h, int w_n, int stride) {
    int oh_n = h / stride, ow_n = w_n / stride;
    int i, oh, ow, kh, kw;
    for (i = 0; i < c; i++) {
        const float* in_c = &in[i * h * w_n];
        const float* w_c = &w[i * 9];
        float bias = b[i];
        float* p_out = &out[i * oh_n * ow_n];
        for (oh = 0; oh < oh_n; oh++) {
            int ih_base = oh * stride - 1;
            for (ow = 0; ow < ow_n; ow++) {
                int iw_base = ow * stride - 1;
                float sum = bias;
                for (kh = 0; kh < 3; kh++) {
                    int ih = ih_base + kh;
                    if (ih >= 0 && ih < h) {
                        const float* in_row = &in_c[ih * w_n];
                        for (kw = 0; kw < 3; kw++) {
                            int iw = iw_base + kw;
                            if (iw >= 0 && iw < w_n) {
                                sum += in_row[iw] * w_c[kh * 3 + kw];
                            }
                        }
                    }
                }
                *p_out++ = (sum > 0.0f) ? sum : 0.0f;
            }
        }
    }
}

/* stride=1 고정, padding=dilation → 출력 크기 = 입력 크기
 * 입력 좌표: ih = oh - dilation + kh * dilation
 *   kh=0: oh-dil,  kh=1: oh,  kh=2: oh+dil  → 유효 수용야 (1+2*dilation) */
void conv3x3_dw_dil_opt(const float* in, float* out, const float* w, const float* b,
                         int c, int h, int w_n, int dilation) {
    int i, oh, ow, kh, kw;
    for (i = 0; i < c; i++) {
        const float* in_c = &in[i * h * w_n];
        const float* w_c  = &w[i * 9];
        float bias = b[i];
        float* p_out = &out[i * h * w_n];
        for (oh = 0; oh < h; oh++) {
            for (ow = 0; ow < w_n; ow++) {
                float sum = bias;
                for (kh = 0; kh < 3; kh++) {
                    int ih = oh - dilation + kh * dilation;
                    if (ih >= 0 && ih < h) {
                        const float* in_row = &in_c[ih * w_n];
                        for (kw = 0; kw < 3; kw++) {
                            int iw = ow - dilation + kw * dilation;
                            if (iw >= 0 && iw < w_n)
                                sum += in_row[iw] * w_c[kh * 3 + kw];
                        }
                    }
                }
                p_out[oh * w_n + ow] = (sum > 0.0f) ? sum : 0.0f;
            }
        }
    }
}

void conv1x1_pw_opt(const float* in, float* out, const float* w, const float* b, int ic_n, int oc_n, int hw) {
    int oc, i, ic;
    for (oc = 0; oc < oc_n; oc++) {
        const float* w_oc = &w[oc * ic_n];
        float bias = b[oc];
        float* p_out = &out[oc * hw];
        for (i = 0; i < hw; i++) {
            float sum = bias;
            for (ic = 0; ic < ic_n; ic++) {
                sum += in[ic * hw + i] * w_oc[ic];
            }
            *p_out++ = (sum > 0.0f) ? sum : 0.0f;
        }
    }
}

void gap_opt(const float* in, float* out, int c, int hw) {
    int i, j;
    float inv_hw = 1.0f / (float)hw;
    for (i = 0; i < c; i++) {
        float sum = 0.0f;
        const float* in_c = &in[i * hw];
        for (j = 0; j < hw; j++) {
            sum += in_c[j];
        }
        out[i] = sum * inv_hw;
    }
}

void linear_opt(const float* in, float* out, const float* w, const float* b, int in_f, int out_f, int use_relu) {
    int i, j;
    for (i = 0; i < out_f; i++) {
        const float* w_i = &w[i * in_f];
        float sum = b[i];
        for (j = 0; j < in_f; j++) {
            sum += in[j] * w_i[j];
        }
        out[i] = use_relu ? ((sum > 0.0f) ? sum : 0.0f) : sum;
    }
}

/* --- [추론 메인 로직: 모든 함수가 위에서 정의되었으므로 에러 없음] --- */
void IeveVPE_forward_vp(const float* img_in, float* py_out) {
    // 160x120x1 -> 80x60x8
    conv3x3_opt(img_in, BUF_A, conv1_w, conv1_b, 1, 8, 120, 160, 2);
    
    // DS Block 1: 80x60x8 -> 40x30x16
    conv3x3_dw_opt(BUF_A, BUF_B, ds1_dw_w, ds1_dw_b, 8, 60, 80, 2);
    conv1x1_pw_opt(BUF_B, BUF_A, ds1_pw_w, ds1_pw_b, 8, 16, 1200); 

    // DS Block 2: 40x30x16 -> 20x15x32
    conv3x3_dw_opt(BUF_A, BUF_B, ds2_dw_w, ds2_dw_b, 16, 30, 40, 2);
    conv1x1_pw_opt(BUF_B, BUF_A, ds2_pw_w, ds2_pw_b, 16, 32, 300);

    // DS Block 3: 20x15x32 -> 20x15x48 (dilation=2, 수용야 5×5)
    conv3x3_dw_dil_opt(BUF_A, BUF_B, ds3_dw_w, ds3_dw_b, 32, 15, 20, 2);
    conv1x1_pw_opt    (BUF_B, BUF_A, ds3_pw_w, ds3_pw_b, 32, 48, 300);

    // DS Block 4: 20x15x48 -> 20x15x64 (dilation=4, 수용야 9×9)
    conv3x3_dw_dil_opt(BUF_A, BUF_B, ds4_dw_w, ds4_dw_b, 48, 15, 20, 4);
    conv1x1_pw_opt    (BUF_B, BUF_A, ds4_pw_w, ds4_pw_b, 48, 64, 300);

    // Global Average Pooling
    gap_opt(BUF_A, VEC_A, 64, 300);

    // Fully Connected Layers
    linear_opt(VEC_A, VEC_B, fc1_w, fc1_b, 64, 32, 1);
    linear_opt(VEC_B, py_out, fc2_w, fc2_b, 32, 1, 0);
    *py_out =*py_out +0.5;
}