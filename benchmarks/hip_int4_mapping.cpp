// Reverse-engineer the RDNA3 INT4 WMMA fragment layout empirically.
//
// Unknowns: for A (16x16, K=16): lane/pos -> (m,k); B: lane/pos -> (k,n);
//           C (16x16 i32): lane/pos -> (m,n).
// Probes (deltas encoded by blockIdx inside the kernel):
//   KA : A = delta(a), B = all-ones  -> C nonzero set = row m_A (frag positions)
//   KB : A = all-ones, B = delta(b)  -> C nonzero set = column n_B
//   KAB: A = delta(a), B = delta(b)  -> single nonzero iff k_A == k_B at (m_A,n_B)
// KA/KB give (m,n) per C position; KAB connected components give consistent
// k labels. Finally a random GEMM through the WMMA is checked against scalar.
#include <hip/hip_runtime.h>
#include <hip/hiprtc.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>

static const char* kKernel = R"(
typedef unsigned int uvec2 __attribute__((vector_size(2 * sizeof(unsigned int))));
typedef int ivec8 __attribute__((vector_size(8 * sizeof(int))));
__device__ __forceinline__ unsigned int fragword(int lane, int elem, int val) {
    // elem 0..511 = lane*16+pos; return this lane's word containing elem, with nibble=val if elem belongs to lane
    // handled by caller via masking; here we build per-lane words for a delta:
    unsigned int w0 = 0, w1 = 0;
    int el = elem / 16, pos = elem % 16;
    if (el == lane) {
        if (pos < 8) w0 = (unsigned int)(val & 0xF) << (pos * 4);
        else w1 = (unsigned int)(val & 0xF) << ((pos - 8) * 4);
    }
    return 0; // placeholder (unused)
}
// mode: 0 = A delta(blockIdx.x), B ones; 1 = A ones, B delta(blockIdx.x);
//       2 = A delta(blockIdx.x), B delta(blockIdx.y); 3 = real GEMM (A/B from global frag arrays)
extern "C" __global__ void probe(const unsigned int* A, const unsigned int* B, int* C, int mode) {
    int lane = threadIdx.x;
    uvec2 a, b;
    if (mode == 3) {
        a[0] = A[lane * 2]; a[1] = A[lane * 2 + 1];
        b[0] = B[lane * 2]; b[1] = B[lane * 2 + 1];
    } else {
        int ea = (mode == 1) ? -1 : (int)blockIdx.x;         // -1 => all ones
        int eb = (mode == 0) ? -1 : (mode == 1 ? (int)blockIdx.x : (int)blockIdx.y);
        a[0]=0; a[1]=0; b[0]=0; b[1]=0;
        for (int p = 0; p < 16; p++) {
            int va = (ea < 0) ? 1 : ((ea == lane * 16 + p) ? 1 : 0);
            int vb = (eb < 0) ? 1 : ((eb == lane * 16 + p) ? 1 : 0);
            if (p < 8) { a[0] |= (unsigned int)va << (p * 4); b[0] |= (unsigned int)vb << (p * 4); }
            else { a[1] |= (unsigned int)va << ((p - 8) * 4); b[1] |= (unsigned int)vb << ((p - 8) * 4); }
        }
    }
    ivec8 c = {0,0,0,0,0,0,0,0};
    ivec8 r = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a, true, b, c, true);
    int base = (blockIdx.y * gridDim.x + blockIdx.x) * 256;
    for (int i = 0; i < 8; i++) C[base + lane * 8 + i] = r[i];
}
)";

static hipFunction_t g_fn;
static void launch(const uint32_t* A, const uint32_t* B, int32_t* C, int gx, int gy, int mode) {
    uint32_t dummy[64] = {0};
    uint32_t *dA, *dB; int32_t* dC;
    hipMalloc(&dA, 256); hipMalloc(&dB, 256);
    hipMalloc(&dC, (size_t)gx * gy * 256 * 4);
    hipMemcpy(dA, A ? A : dummy, 256, hipMemcpyHostToDevice);
    hipMemcpy(dB, B ? B : dummy, 256, hipMemcpyHostToDevice);
    void* args[] = { &dA, &dB, &dC, &mode };
    hipModuleLaunchKernel(g_fn, gx, gy, 1, 32, 1, 1, 0, 0, args, 0);
    hipDeviceSynchronize();
    hipMemcpy(C, dC, (size_t)gx * gy * 256 * 4, hipMemcpyDeviceToHost);
    hipFree(dA); hipFree(dB); hipFree(dC);
}

int main() {
    hiprtcProgram prog;
    if (hiprtcCreateProgram(&prog, kKernel, "probe.cpp", 0, NULL, NULL) != HIPRTC_SUCCESS) return 1;
    const char* opts[] = { "--offload-arch=gfx1102" };
    if (hiprtcCompileProgram(prog, 1, opts) != HIPRTC_SUCCESS) {
        size_t sz = 0; hiprtcGetProgramLogSize(prog, &sz);
        char* log = (char*)malloc(sz + 1); hiprtcGetProgramLog(prog, log);
        printf("compile failed:\n%s\n", log); return 2;
    }
    size_t cs = 0; hiprtcGetCodeSize(prog, &cs);
    void* cubin = malloc(cs); hiprtcGetCode(prog, (char*)cubin);
    hipModule_t mod; hipModuleLoadData(&mod, cubin);
    hipModuleGetFunction(&g_fn, mod, "probe");

    const int E = 512;
    int32_t* CA = (int32_t*)malloc((size_t)E * 256 * 4);
    int32_t* CB = (int32_t*)malloc((size_t)E * 256 * 4);
    launch(NULL, NULL, CA, E, 1, 0);
    launch(NULL, NULL, CB, E, 1, 1);
    printf("KA nonzero counts (expect 16):");
    for (int a = 0; a < 64; a++) { int c = 0; for (int cp = 0; cp < 256; cp++) c += CA[a * 256 + cp] != 0; printf(" %d", c); }
    printf("\nKB nonzero counts (expect 16):");
    for (int b = 0; b < 64; b++) { int c = 0; for (int cp = 0; cp < 256; cp++) c += CB[b * 256 + cp] != 0; printf(" %d", c); }
    printf("\nKA values sample a=0:");
    for (int cp = 0; cp < 256; cp++) if (CA[cp]) printf(" cp%d=%d", cp, CA[cp]);
    printf("\n");

    // C position index cp = lane*8+pos (0..255). Row set from KA, col set from KB.
    int crow[256], ccol[256];
    for (int i = 0; i < 256; i++) crow[i] = ccol[i] = -1;
    int m_of_a[512], n_of_b[512];
    for (int a = 0; a < E; a++) {
        // find row: positions where CA[a][cp] != 0 must share one row.
        // Assign row id by first-seen position group: use union-like labeling by
        // checking overlap between sets of different a.
        m_of_a[a] = -1;
        for (int cp = 0; cp < 256; cp++) if (CA[a * 256 + cp]) { m_of_a[a] = cp; break; }
    }
    // Label rows: two a's share row iff their nonzero sets are identical.
    int row_id[256]; int nrows = 0;
    int a_row[512];
    for (int a = 0; a < E; a++) {
        int found = -1;
        for (int r = 0; r < nrows; r++) {
            int rep = -1;
            for (int a2 = 0; a2 < a; a2++) if (a_row[a2] == r) { rep = a2; break; }
            if (rep >= 0 && memcmp(&CA[a * 256], &CA[rep * 256], 256 * 4) == 0) { found = r; break; }
        }
        a_row[a] = found >= 0 ? found : nrows++;
    }
    int col_id[256]; int ncols = 0;
    int b_col[512];
    for (int b = 0; b < E; b++) {
        int found = -1;
        for (int cix = 0; cix < ncols; cix++) {
            int rep = -1;
            for (int b2 = 0; b2 < b; b2++) if (b_col[b2] == cix) { rep = b2; break; }
            if (rep >= 0 && memcmp(&CB[b * 256], &CB[rep * 256], 256 * 4) == 0) { found = cix; break; }
        }
        b_col[b] = found >= 0 ? found : ncols++;
    }
    printf("distinct rows=%d cols=%d (expect 16/16)\n", nrows, ncols);
    for (int cp = 0; cp < 256; cp++) {
        // cp gets row r if appears in KA set for row r, col c if in KB set for col c
        for (int a = 0; a < E && crow[cp] < 0; a++) if (CA[a * 256 + cp]) crow[cp] = a_row[a];
        for (int b = 0; b < E && ccol[cp] < 0; b++) if (CB[b * 256 + cp]) ccol[cp] = b_col[b];
    }

    // KAB sweep: 512x512 blocks, record first nonzero position (or -1), and C value.
    int32_t* CAB = (int32_t*)malloc((size_t)E * E * 256 * 4);
    launch(NULL, NULL, CAB, E, E, 2);
    // match[a][b] = cp or -1
    int* match = (int*)malloc((size_t)E * E * sizeof(int));
    for (int a = 0; a < E; a++)
        for (int b = 0; b < E; b++) {
            int m = -1;
            const int32_t* cc = &CAB[((size_t)b * E + a) * 256];
            for (int cp = 0; cp < 256; cp++) if (cc[cp]) { m = cp; break; }
            match[a * E + b] = m;
        }
    // connected components on bipartite A-B match graph -> k labels
    int ka[512], kb[512];
    for (int i = 0; i < E; i++) ka[i] = kb[i] = -1;
    int nk = 0;
    int stack[1024];
    for (int a = 0; a < E; a++) {
        if (ka[a] >= 0) continue;
        int sp = 0; stack[sp++] = a; ka[a] = nk;
        while (sp) {
            int cur = stack[--sp];
            if (cur >= 0) { // A node cur
                for (int b = 0; b < E; b++) if (match[cur * E + b] >= 0 && kb[b] < 0) { kb[b] = nk; stack[sp++] = -1 - b; }
            } else { // B node -1-cur
                int b = -1 - cur;
                for (int a2 = 0; a2 < E; a2++) if (match[a2 * E + b] >= 0 && ka[a2] < 0) { ka[a2] = nk; stack[sp++] = a2; }
            }
        }
        nk++;
    }
    printf("k components=%d (expect 16)\n", nk);

    // emit mapping tables as C arrays
    printf("\n// A elem (lane*16+pos) -> (m,k):\nstatic const int8_t kA_m[512] = {");
    for (int a = 0; a < E; a++) printf("%d%s", a_row[a], a + 1 < E ? "," : "");
    printf("};\nstatic const int8_t kA_k[512] = {");
    for (int a = 0; a < E; a++) printf("%d%s", ka[a], a + 1 < E ? "," : "");
    printf("};\n// B elem -> (k,n):\nstatic const int8_t kB_k[512] = {");
    for (int b = 0; b < E; b++) printf("%d%s", kb[b], b + 1 < E ? "," : "");
    printf("};\nstatic const int8_t kB_n[512] = {");
    for (int b = 0; b < E; b++) printf("%d%s", b_col[b], b + 1 < E ? "," : "");
    printf("};\n// C pos (lane*8+pos) -> (m,n):\nstatic const int8_t kC_m[256] = {");
    for (int cp = 0; cp < 256; cp++) printf("%d%s", crow[cp], cp + 1 < 256 ? "," : "");
    printf("};\nstatic const int8_t kC_n[256] = {");
    for (int cp = 0; cp < 256; cp++) printf("%d%s", ccol[cp], cp + 1 < 256 ? "," : "");
    printf("};\n");

    // verify: random A(16x16) B(16x16) int4 in [-7,7], pack frags via maps, WMMA, compare
    srand(42);
    int Am[16][16], Bm[16][16], Cm[16][16];
    for (int i = 0; i < 16; i++) for (int j = 0; j < 16; j++) { Am[i][j] = rand() % 15 - 7; Bm[i][j] = rand() % 15 - 7; Cm[i][j] = 0; }
    for (int i = 0; i < 16; i++) for (int k = 0; k < 16; k++) for (int j = 0; j < 16; j++) Cm[i][j] += Am[i][k] * Bm[k][j];
    uint32_t Aw[64] = {0}, Bw[64] = {0};
    for (int e = 0; e < 512; e++) {
        int lane = e / 16, pos = e % 16, w = lane * 2 + pos / 8, sh = (pos % 8) * 4;
        Aw[w] |= (uint32_t)(Am[a_row[e]][ka[e]] & 0xF) << sh;
        Bw[w] |= (uint32_t)(Bm[kb[e]][b_col[e]] & 0xF) << sh;
    }
    int32_t* CG = (int32_t*)malloc(256 * 4);
    launch(Aw, Bw, CG, 1, 1, 3);
    int bad = 0;
    for (int cp = 0; cp < 256; cp++) {
        int expect = Cm[crow[cp]][ccol[cp]];
        if (CG[cp] != expect) { if (bad < 5) printf("mismatch cp=%d got %d expect %d\n", cp, CG[cp], expect); bad++; }
    }
    printf("\nverify random INT4 WMMA: %s (%d mismatches)\n", bad ? "FAIL" : "PASS", bad);
    return bad != 0;
}
