// SPDX-License-Identifier: MIT
#include "tf_pose_fp32.h"
#define TF_PLAN_PREFIX tf_vp
#define TF_PLAN_FP32 pose::Projections
#include "../turn_detect/tf_turn_detect_engine.mm"

extern "C" uint64_t tf_vp_completed_steps(void* handle) {
    return handle ? static_cast<Engine*>(handle)->kernels().completed_steps() : 0;
}
