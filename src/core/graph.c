#include "lecnn/graph.h"

lecnn_graph* lecnn_graph_create(void) {
    return (lecnn_graph*)calloc(1, sizeof(lecnn_graph));
}
void lecnn_graph_destroy(lecnn_graph* g) {
    if (!g) return;
    for (uint32_t i = 0; i < g->slot_count; i++) {
        free(g->slots[i].data); free(g->slots[i].scales);
        /* device_buffer is freed by a Vulkan context before graph destruction
           if the context outlives the graph; to stay safe the Vulkan executor
           releases transient buffers itself (see executor). Persistent weight
           buffers are released by lecnn_context_destroy users via graph exec
           cleanup flag. */
    }
    free(g->slots); free(g->nodes); free(g);
}
uint32_t lecnn_graph_add_slot(lecnn_graph* g) {
    if (!g) return UINT32_MAX;
    if (g->slot_count == g->slot_cap) {
        uint32_t nc = g->slot_cap ? g->slot_cap * 2 : 16;
        lecnn_tensor* ns = (lecnn_tensor*)realloc(g->slots, nc * sizeof(lecnn_tensor));
        if (!ns) return UINT32_MAX;
        memset(ns + g->slot_cap, 0, (nc - g->slot_cap) * sizeof(lecnn_tensor));
        g->slots = ns; g->slot_cap = nc;
    }
    return g->slot_count++;
}
uint32_t lecnn_graph_add_weight(lecnn_graph* g, lecnn_dtype dtype, int32_t dims, const int64_t* shape) {
    uint32_t idx = lecnn_graph_add_slot(g);
    if (idx == UINT32_MAX) return idx;
    if (lecnn_tensor_create(&g->slots[idx], dtype, dims, shape) != LECNN_OK) return UINT32_MAX;
    g->slots[idx].flags |= LECNN_TENSOR_WEIGHT;
    return idx;
}
lecnn_status lecnn_graph_add_node(lecnn_graph* g, const lecnn_node* node) {
    if (!g || !node) return LECNN_ERR_INVALID_ARGUMENT;
    if (g->node_count == g->node_cap) {
        uint32_t nc = g->node_cap ? g->node_cap * 2 : 16;
        lecnn_node* nn = (lecnn_node*)realloc(g->nodes, nc * sizeof(lecnn_node));
        if (!nn) return LECNN_ERR_OUT_OF_MEMORY;
        g->nodes = nn; g->node_cap = nc;
    }
    g->nodes[g->node_count++] = *node;
    return LECNN_OK;
}
