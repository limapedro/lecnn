#pragma once
#include "lecnn/backend.h"
struct lecnn_context {
    lecnn_backend_kind backend;
    double last_execute_ms;
    double last_gpu_ms;
    char device_name[160];
    void* vk; /* vk_ctx* when backend==VULKAN */
    void* rocm; /* rocm_ctx* when backend==ROCM */
};
