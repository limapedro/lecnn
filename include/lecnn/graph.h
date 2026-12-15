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
    LECNN_OP_MAXPOOL2D = 8,
    LECNN_OP_AVGPOOL2D = 9,
    LECNN_OP_GLOBAL_AVGPOOL = 10, /* mean over H,W -> [N,C,1,1] */
    LECNN_OP_SIGMOID = 11,
    LECNN_OP_SILU = 12,
    LECNN_OP_GELU = 13,           /* tanh approximation */
    LECNN_OP_MISH = 14,
    LECNN_OP_TANH = 15,
    LECNN_OP_SOFTMAX_CH = 16,     /* softmax over channel axis (axis=1) */
    LECNN_OP_CHANNEL_AFFINE = 17, /* y = x*weight[c] + bias[c] (folded BatchNorm) */
    LECNN_OP_RESIZE = 18,         /* upscale=mode 0=nearest 1=bilinear; kernel_h/w = out H/W */
    LECNN_OP_RESHAPE = 19,        /* output shape = stored output-slot shape */
    LECNN_OP_LINEAR = 20,         /* weight [out,in] (2D slot), bias [out]; input [B,in] */
    LECNN_OP_TRANSPOSE = 21,      /* upscale packs perm: p0 | p1<<2 | p2<<4 | p3<<6 (4D only) */
    LECNN_OP_HARDSWISH = 22,
    LECNN_OP_SUB = 23,
    LECNN_OP_DIV = 24,
    LECNN_OP_ERF = 25,
    LECNN_OP_SLICE_CH = 26,       /* channel slice [kernel_h, kernel_w) (kernel fields reused) */
    LECNN_OP_CHANNEL_SHUFFLE = 27, /* upscale = group count g */
    LECNN_OP_SOFTPLUS = 28,
    LECNN_OP_LAYERNORM_CH = 29,    /* over channels per spatial pos; weight=gamma, bias=beta, alpha=eps */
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
    uint32_t upscale;         /* PixelShuffle factor / Resize mode / Transpose packed perm */
    uint32_t kernel_h;        /* POOL kernel height; RESIZE output height; CONV2D dilation_h (0/1 = none) */
    uint32_t kernel_w;        /* POOL kernel width;  RESIZE output width;  CONV2D dilation_w (0/1 = none) */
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
