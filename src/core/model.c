#include "lecnn/model.h"
#include <stdio.h>
#include <math.h>

static lecnn_status wr(FILE* f, const void* p, size_t n) { return fwrite(p, 1, n, f) == n ? LECNN_OK : LECNN_ERR_IO; }
static lecnn_status rd(FILE* f, void* p, size_t n) { return fread(p, 1, n, f) == n ? LECNN_OK : LECNN_ERR_IO; }

lecnn_status lecnn_model_save(const lecnn_graph* graph, const char* path) {
    if (!graph || !path) return LECNN_ERR_INVALID_ARGUMENT;
    FILE* f = fopen(path, "wb"); if (!f) return LECNN_ERR_IO;
    lecnn_status st = LECNN_OK;
    char magic[4] = { 'L', 'E', 'C', 'N' };
    uint32_t version = 4, sc = graph->slot_count, nc = graph->node_count;
    st = wr(f, magic, 4); st |= wr(f, &version, 4); st |= wr(f, &sc, 4); st |= wr(f, &nc, 4);
    st |= wr(f, &graph->input_slot, 4); st |= wr(f, &graph->output_slot, 4);
    for (uint32_t i = 0; i < sc && st == LECNN_OK; i++) {
        const lecnn_tensor* t = &graph->slots[i];
        uint32_t hdr[3] = { (uint32_t)t->dtype, (uint32_t)t->dims, t->flags };
        uint64_t bytes = (t->flags & LECNN_TENSOR_WEIGHT) ? (uint64_t)t->size_bytes : 0;
        st = wr(f, hdr, sizeof(hdr)); st |= wr(f, t->shape, sizeof(int64_t) * 4); st |= wr(f, &bytes, 8);
        if (bytes && t->data) st = wr(f, t->data, (size_t)bytes);
        uint32_t nsc = t->scales ? t->num_scales : 0;
        st |= wr(f, &nsc, 4);
        if (nsc && t->scales) st |= wr(f, t->scales, (size_t)nsc * sizeof(float));
    }
    for (uint32_t i = 0; i < nc && st == LECNN_OK; i++) {
        const lecnn_node* n = &graph->nodes[i];
        st = wr(f, n, sizeof(*n));
    }
    fclose(f);
    return st;
}
lecnn_status lecnn_model_load(lecnn_graph** out, const char* path) {
    if (!out || !path) return LECNN_ERR_INVALID_ARGUMENT;
    FILE* f = fopen(path, "rb"); if (!f) return LECNN_ERR_IO;
    char magic[4]; uint32_t version, sc, nc, in_slot, out_slot;
    if (rd(f, magic, 4) || memcmp(magic, "LECN", 4)) { fclose(f); return LECNN_ERR_INVALID_MODEL; }
    if (rd(f, &version, 4) || version != 4) { fclose(f); return LECNN_ERR_INVALID_MODEL; }
    lecnn_graph* g = lecnn_graph_create(); if (!g) { fclose(f); return LECNN_ERR_OUT_OF_MEMORY; }
    if (rd(f, &sc, 4) || rd(f, &nc, 4) || rd(f, &in_slot, 4) || rd(f, &out_slot, 4)) { fclose(f); lecnn_graph_destroy(g); return LECNN_ERR_INVALID_MODEL; }
    g->input_slot = in_slot; g->output_slot = out_slot;
    for (uint32_t i = 0; i < sc; i++) {
        uint32_t hdr[3]; int64_t shape[4]; uint64_t bytes;
        if (rd(f, hdr, sizeof(hdr)) || rd(f, shape, sizeof(shape)) || rd(f, &bytes, 8)) { fclose(f); lecnn_graph_destroy(g); return LECNN_ERR_INVALID_MODEL; }
        uint32_t idx = lecnn_graph_add_slot(g);
        lecnn_tensor* t = &g->slots[idx];
        t->dtype = (lecnn_dtype)hdr[0]; t->dims = (int32_t)hdr[1]; t->flags = hdr[2];
        t->layout = LECNN_LAYOUT_NCHW;
        for (int k = 0; k < 4; k++) t->shape[k] = shape[k];
        lecnn_tensor_recompute_strides(t);
        t->size_bytes = (size_t)bytes;
        if (bytes) {
            t->data = (float*)malloc((size_t)bytes);
            if (!t->data || rd(f, t->data, (size_t)bytes)) { fclose(f); lecnn_graph_destroy(g); return LECNN_ERR_INVALID_MODEL; }
        }
        uint32_t nsc = 0;
        if (rd(f, &nsc, 4)) { fclose(f); lecnn_graph_destroy(g); return LECNN_ERR_INVALID_MODEL; }
        t->num_scales = nsc;
        if (nsc) {
            t->scales = (float*)malloc((size_t)nsc * sizeof(float));
            if (!t->scales || rd(f, t->scales, (size_t)nsc * sizeof(float))) { fclose(f); lecnn_graph_destroy(g); return LECNN_ERR_INVALID_MODEL; }
        }
    }
    for (uint32_t i = 0; i < nc; i++) {
        lecnn_node n; if (rd(f, &n, sizeof(n))) { fclose(f); lecnn_graph_destroy(g); return LECNN_ERR_INVALID_MODEL; }
        lecnn_graph_add_node(g, &n);
    }
    fclose(f);
    *out = g;
    return LECNN_OK;
}
static lecnn_status add_conv_g(lecnn_graph* g, uint32_t in, uint32_t cin, uint32_t cout, uint32_t k, uint32_t groups, uint32_t relu, uint32_t* out_slot, uint32_t* seed) {
    if (!groups || cin % groups || cout % groups) return LECNN_ERR_INVALID_ARGUMENT;
    int64_t ws[4] = { (int64_t)cout, (int64_t)(cin / groups), (int64_t)k, (int64_t)k };
    int64_t bs[4] = { (int64_t)cout, 1, 1, 1 };
    uint32_t wi = lecnn_graph_add_weight(g, LECNN_F32, 4, ws);
    uint32_t bi = lecnn_graph_add_weight(g, LECNN_F32, 4, bs);
    if (wi == UINT32_MAX || bi == UINT32_MAX) return LECNN_ERR_OUT_OF_MEMORY;
    float fan = sqrtf(2.0f / (float)((cin / groups) * k * k)); /* He-ish init so activations don't vanish */
    lecnn_tensor_fill_random(&g->slots[wi], fan, seed);
    lecnn_tensor_fill(&g->slots[bi], 0.0f);
    uint32_t o = lecnn_graph_add_slot(g);
    lecnn_node nd; memset(&nd, 0, sizeof(nd));
    nd.op = LECNN_OP_CONV2D; nd.input_count = 1; nd.inputs[0] = in;
    nd.weight = wi; nd.bias = bi; nd.output = o;
    nd.stride_h = nd.stride_w = 1; nd.pad_h = nd.pad_w = (int32_t)(k / 2);
    nd.groups = groups; nd.relu = relu;
    lecnn_status st = lecnn_graph_add_node(g, &nd);
    *out_slot = o;
    return st;
}
lecnn_status lecnn_model_build_espcn(lecnn_graph** out, uint32_t scale, uint32_t c1, uint32_t c2, uint32_t seed) {
    if (!out || scale == 0 || c1 == 0 || c2 == 0) return LECNN_ERR_INVALID_ARGUMENT;
    lecnn_graph* g = lecnn_graph_create(); if (!g) return LECNN_ERR_OUT_OF_MEMORY;
    uint32_t s = seed ? seed : 12345u;
    uint32_t in = lecnn_graph_add_slot(g);
    int64_t ish[4] = { 1, 3, 1, 1 }; /* placeholder; resized by caller before execute */
    lecnn_tensor_create(&g->slots[in], LECNN_F32, 4, ish);
    g->input_slot = in;
    uint32_t cur;
    lecnn_status st = add_conv_g(g, in, 3, c1, 5, 1, 1, &cur, &s);
    if (!st) st = add_conv_g(g, cur, c1, c2, 3, 1, 1, &cur, &s);
    if (!st) st = add_conv_g(g, cur, c2, 3 * scale * scale, 3, 1, 0, &cur, &s);
    if (!st) {
        uint32_t o = lecnn_graph_add_slot(g);
        lecnn_node nd; memset(&nd, 0, sizeof(nd));
        nd.op = LECNN_OP_PIXELSHUFFLE; nd.input_count = 1; nd.inputs[0] = cur;
        nd.weight = nd.bias = UINT32_MAX; nd.output = o; nd.upscale = scale;
        st = lecnn_graph_add_node(g, &nd);
        g->output_slot = o;
    }
    if (st) { lecnn_graph_destroy(g); return st; }
    *out = g;
    return LECNN_OK;
}
lecnn_status lecnn_graph_add_conv(lecnn_graph* g, uint32_t in, uint32_t cin, uint32_t cout,
                                  uint32_t k, uint32_t groups, uint32_t relu,
                                  uint32_t* seed, uint32_t* out_slot) {
    if (!g || !seed || !out_slot) return LECNN_ERR_INVALID_ARGUMENT;
    return add_conv_g(g, in, cin, cout, k, groups, relu, out_slot, seed);
}
lecnn_status lecnn_graph_add_concat(lecnn_graph* g, uint32_t a, uint32_t b, uint32_t* out_slot) {
    if (!g || !out_slot) return LECNN_ERR_INVALID_ARGUMENT;
    uint32_t o = lecnn_graph_add_slot(g);
    lecnn_node nd; memset(&nd, 0, sizeof(nd));
    nd.op = LECNN_OP_CONCAT; nd.input_count = 2; nd.inputs[0] = a; nd.inputs[1] = b;
    nd.weight = nd.bias = UINT32_MAX; nd.output = o; nd.axis = 1;
    lecnn_status st = lecnn_graph_add_node(g, &nd);
    *out_slot = o;
    return st;
}
lecnn_status lecnn_model_add_residual_block(lecnn_graph* g, uint32_t input,
                                            uint32_t channels, uint32_t* seed,
                                            uint32_t* out_slot) {
    if (!g || !seed || !out_slot || channels == 0) return LECNN_ERR_INVALID_ARGUMENT;
    uint32_t a, b;
    lecnn_status st = add_conv_g(g, input, channels, channels, 3, 1, 1, &a, seed);
    if (st) return st;
    st = add_conv_g(g, a, channels, channels, 3, 1, 0, &b, seed);
    if (st) return st;
    uint32_t o = lecnn_graph_add_slot(g);
    lecnn_node nd; memset(&nd, 0, sizeof(nd));
    nd.op = LECNN_OP_ADD; nd.input_count = 2; nd.inputs[0] = input; nd.inputs[1] = b;
    nd.weight = nd.bias = UINT32_MAX; nd.output = o;
    st = lecnn_graph_add_node(g, &nd);
    *out_slot = o;
    return st;
}
static lecnn_status add_leaky(lecnn_graph* g, uint32_t in, float alpha, uint32_t* out_slot) {
    uint32_t o = lecnn_graph_add_slot(g);
    lecnn_node nd; memset(&nd, 0, sizeof(nd));
    nd.op = LECNN_OP_LEAKY_RELU; nd.input_count = 1; nd.inputs[0] = in;
    nd.weight = nd.bias = UINT32_MAX; nd.output = o; nd.alpha = alpha;
    *out_slot = o;
    return lecnn_graph_add_node(g, &nd);
}
static lecnn_status add_add(lecnn_graph* g, uint32_t a, uint32_t b, uint32_t* out_slot) {
    uint32_t o = lecnn_graph_add_slot(g);
    lecnn_node nd; memset(&nd, 0, sizeof(nd));
    nd.op = LECNN_OP_ADD; nd.input_count = 2; nd.inputs[0] = a; nd.inputs[1] = b;
    nd.weight = nd.bias = UINT32_MAX; nd.output = o;
    *out_slot = o;
    return lecnn_graph_add_node(g, &nd);
}
lecnn_status lecnn_model_add_rrdb_block(lecnn_graph* g, uint32_t input,
                                        uint32_t channels, float beta, float leak,
                                        uint32_t* seed, uint32_t* out_slot) {
    if (!g || !seed || !out_slot || !channels) return LECNN_ERR_INVALID_ARGUMENT;
    uint32_t x1, x2, x3, x4, x5, cc, cur;
    lecnn_status st;
    st = add_conv_g(g, input, channels, channels, 3, 1, 0, &x1, seed);
    if (st) return st;
    st = add_leaky(g, x1, leak, &x1); if (st) return st;
    st = lecnn_graph_add_concat(g, input, x1, &cc); if (st) return st;
    st = add_conv_g(g, cc, 2 * channels, channels, 3, 1, 0, &x2, seed); if (st) return st;
    st = add_leaky(g, x2, leak, &x2); if (st) return st;
    st = lecnn_graph_add_concat(g, cc, x2, &cc); if (st) return st;
    st = add_conv_g(g, cc, 3 * channels, channels, 3, 1, 0, &x3, seed); if (st) return st;
    st = add_leaky(g, x3, leak, &x3); if (st) return st;
    st = lecnn_graph_add_concat(g, cc, x3, &cc); if (st) return st;
    st = add_conv_g(g, cc, 4 * channels, channels, 3, 1, 0, &x4, seed); if (st) return st;
    st = add_leaky(g, x4, leak, &x4); if (st) return st;
    st = lecnn_graph_add_concat(g, cc, x4, &cc); if (st) return st;
    st = add_conv_g(g, cc, 5 * channels, channels, 3, 1, 0, &x5, seed); if (st) return st;
    /* fold residual scale beta into conv5 weights/bias: out = input + beta*x5 */
    {
        lecnn_node* last = &g->nodes[g->node_count - 1];
        lecnn_tensor* w = &g->slots[last->weight];
        for (int64_t i = 0; i < lecnn_tensor_numel(w); i++) w->data[i] *= beta;
        if (last->bias != UINT32_MAX) {
            lecnn_tensor* b = &g->slots[last->bias];
            for (int64_t i = 0; i < lecnn_tensor_numel(b); i++) b->data[i] *= beta;
        }
    }
    (void)cur;
    return add_add(g, input, x5, out_slot);
}
lecnn_status lecnn_model_build_esrgan(lecnn_graph** out, uint32_t scale,
                                      uint32_t channels, uint32_t blocks,
                                      uint32_t seed) {
    if (!out || (scale != 2 && scale != 4) || !channels) return LECNN_ERR_INVALID_ARGUMENT;
    lecnn_graph* g = lecnn_graph_create(); if (!g) return LECNN_ERR_OUT_OF_MEMORY;
    uint32_t s = seed ? seed : 4242u;
    uint32_t in = lecnn_graph_add_slot(g);
    int64_t ish[4] = { 1, 3, 1, 1 };
    lecnn_tensor_create(&g->slots[in], LECNN_F32, 4, ish);
    g->input_slot = in;
    uint32_t head, cur;
    lecnn_status st = add_conv_g(g, in, 3, channels, 3, 1, 0, &head, &s);
    cur = head;
    for (uint32_t i = 0; !st && i < blocks; i++)
        st = lecnn_model_add_rrdb_block(g, cur, channels, 0.2f, 0.2f, &s, &cur);
    if (!st) st = add_conv_g(g, cur, channels, channels, 3, 1, 0, &cur, &s);
    if (!st) st = add_add(g, head, cur, &cur);
    uint32_t stages = (scale == 4) ? 2 : 1;
    for (uint32_t i = 0; !st && i < stages; i++) {
        uint32_t up;
        st = add_conv_g(g, cur, channels, channels * 4, 3, 1, 0, &up, &s);
        if (st) break;
        uint32_t o = lecnn_graph_add_slot(g);
        lecnn_node nd; memset(&nd, 0, sizeof(nd));
        nd.op = LECNN_OP_PIXELSHUFFLE; nd.input_count = 1; nd.inputs[0] = up;
        nd.weight = nd.bias = UINT32_MAX; nd.output = o; nd.upscale = 2;
        st = lecnn_graph_add_node(g, &nd);
        cur = o;
    }
    if (!st) st = add_conv_g(g, cur, channels, 3, 3, 1, 0, &cur, &s);
    if (st) { lecnn_graph_destroy(g); return st; }
    g->output_slot = cur;
    *out = g;
    return LECNN_OK;
}
lecnn_status lecnn_model_build_residual_sr(lecnn_graph** out, uint32_t scale,
                                           uint32_t channels, uint32_t blocks,
                                           uint32_t seed) {
    if (!out || scale == 0 || channels == 0) return LECNN_ERR_INVALID_ARGUMENT;
    lecnn_graph* g = lecnn_graph_create(); if (!g) return LECNN_ERR_OUT_OF_MEMORY;
    uint32_t s = seed ? seed : 777u;
    uint32_t in = lecnn_graph_add_slot(g);
    int64_t ish[4] = { 1, 3, 1, 1 };
    lecnn_tensor_create(&g->slots[in], LECNN_F32, 4, ish);
    g->input_slot = in;
    uint32_t cur;
    lecnn_status st = add_conv_g(g, in, 3, channels, 3, 1, 1, &cur, &s);
    for (uint32_t i = 0; !st && i < blocks; i++)
        st = lecnn_model_add_residual_block(g, cur, channels, &s, &cur);
    if (!st) st = add_conv_g(g, cur, channels, 3 * scale * scale, 3, 1, 0, &cur, &s);
    if (!st) {
        uint32_t o = lecnn_graph_add_slot(g);
        lecnn_node nd; memset(&nd, 0, sizeof(nd));
        nd.op = LECNN_OP_PIXELSHUFFLE; nd.input_count = 1; nd.inputs[0] = cur;
        nd.weight = nd.bias = UINT32_MAX; nd.output = o; nd.upscale = scale;
        st = lecnn_graph_add_node(g, &nd);
        g->output_slot = o;
    }
    if (st) { lecnn_graph_destroy(g); return st; }
    *out = g;
    return LECNN_OK;
}
