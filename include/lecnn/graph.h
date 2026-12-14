#pragma once
#include "lecnn/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum lecnn_op {
    LECNN_OP_CONV2D = 0,
    LECNN_OP_RELU = 1,
    LECNN_OP_PIXELSHUFFLE = 2,
    LECNN_OP_ADD = 3,
    LECNN_OP_LEAKY_RELU = 4,
    LECNN_OP_MUL = 5,
    LECNN_OP_CLAMP = 6,
    LECNN_OP_CONCAT = 7,
} lecnn_op;

typedef struct lecnn_node {
    lecnn_op op;
    uint32_t input_count;
    uint32_t inputs[2];       /* tensor slot indices */
    uint32_t weight;          /* slot index, UINT32_MAX if none */
    uint32_t bias;            /* slot index, UINT32_MAX if none */
    uint32_t output;          /* tensor slot index */
    /* scalar params */
    uint32_t stride_h, stride_w;
    int32_t  pad_h, pad_w;
    uint32_t groups;
    uint32_t relu;            /* fused activation for CONV2D */
    float    alpha;           /* LeakyReLU slope; Clamp min */
    float    beta;            /* Clamp max */
    uint32_t upscale;         /* PixelShuffle factor */
    uint32_t axis;            /* Concat axis (1 = channel, NCHW) */
} lecnn_node;

typedef struct lecnn_graph {
    lecnn_tensor* slots;
    uint32_t slot_count, slot_cap;
    lecnn_node* nodes;
    uint32_t node_count, node_cap;
    uint32_t input_slot;
    uint32_t output_slot;
} lecnn_graph;

lecnn_graph* lecnn_graph_create(void);
void lecnn_graph_destroy(lecnn_graph* g);
/* Add an empty slot; returns slot index or UINT32_MAX on failure. */
uint32_t lecnn_graph_add_slot(lecnn_graph* g);
/* Add a weight slot with host data already set on the slot (caller fills after). */
uint32_t lecnn_graph_add_weight(lecnn_graph* g, lecnn_dtype dtype,
                                int32_t dims, const int64_t* shape);
lecnn_status lecnn_graph_add_node(lecnn_graph* g, const lecnn_node* node);

#ifdef __cplusplus
}
#endif
