// SPDX-License-Identifier: MIT
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// CUDA uses device and graph. Metal selects the system default device.
void* tf_zonos3_create(const char* weights, const char* shader, int device);
void tf_zonos3_destroy(void* engine);
const char* tf_zonos3_last_error(void);
int tf_zonos3_reset(void* engine);
// IDs are [rows, 11], ten audio columns followed by one text column. Conditioning
// row indices are relative to this call. Logits and route pairs describe the last row.
int tf_zonos3_forward(void* engine, const int32_t* ids, int rows, const float* speaker,
                      int speaker_row, const int32_t* buckets, int condition_row,
                      const float* deltas, int graph, float* logits, int32_t* routes);
// Codes are [frames, 10]. Audio has exactly frames * 2940 float samples.
int tf_zonos3_decode(void* engine, const int32_t* codes, int frames, float* audio);

// Metal only. Loads the codec decoder without the language model and keeps FP32
// activations, as the original MLX decoder does. Only decode accepts this engine.
void* tf_zonos3_decoder_create(const char* weights, const char* shader);
// Kernels encoded by the last completed decode, or -1 without one.
int tf_zonos3_decode_kernels(void* engine);

#ifdef __cplusplus
}
#endif
