// ArUco marker detection kernels (4x4 markers with a one-cell border). Compiled at run time by
// metamorphysics.aruco with NVRTC; no OpenCV. Image coordinates put pixel centres on integers.
// Everything runs on the GPU; the host only launches kernels and finally copies the few results back.
//
// Per threshold window (the host runs several):
//   box_rows -> threshold            adaptive threshold: dark if gray <= local mean - constant
//   init_window, ccl_merge x K, ccl_flatten   8-connected components by union-find
//   stats, pick                      per-component size and bounding box -> candidate list
//   corners                          one block per candidate: its four corners as extreme pixels
// Then, over all quads from all windows:
//   edge_points, fit_quads           sub-pixel sides (steepest grey change, robust line fits), corners, homography
//   sample_cells, decode_quads       6x6 cell means, Otsu, border check, dictionary match in 4 rotations
//   finalize                         one detection per marker id, compacted into the results
typedef unsigned char u8;

#define BLOCK 256
#define EDGE_SAMPLES 16
#define MAX_QUADS 512
#define MAX_RESULTS 64

__device__ __forceinline__ int clampi(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }

__device__ int find_root(int* parent, int i) {
    for (;;) {
        int p = parent[i];
        if (p == i) return i;
        int g = parent[p];
        parent[i] = g;  // path halving
        i = g;
    }
}

__device__ float bilinear(const u8* gray, int w, int h, float x, float y) {
    x = fminf(fmaxf(x, 0.f), (float)(w - 1) - 1e-3f);
    y = fminf(fmaxf(y, 0.f), (float)(h - 1) - 1e-3f);
    int x0 = (int)x, y0 = (int)y;
    float fx = x - x0, fy = y - y0;
    const u8* p = gray + y0 * w + x0;
    return ((float)p[0] * (1.f - fx) + (float)p[1] * fx) * (1.f - fy) +
           ((float)p[w] * (1.f - fx) + (float)p[w + 1] * fx) * fy;
}

extern "C" {

// img: rows `pitch` bytes apart, `channels` bytes per pixel (1 grey, 3 BGR, 4 BGRA); swap = RGB order.
__global__ void gray_from_image(const u8* img, long long pitch, int channels, int swap, int w, int h, u8* gray) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    const u8* p = img + (long long)y * pitch + (long long)x * channels;
    float v;
    if (channels == 1) {
        v = p[0];
    } else {
        float b = p[0], g = p[1], r = p[2];
        if (swap) { float t = b; b = r; r = t; }
        v = 0.299f * r + 0.587f * g + 0.114f * b;
    }
    gray[y * w + x] = (u8)(v + 0.5f);
}

__global__ void box_rows(const u8* gray, int w, int h, int half, int* rows) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int s = 0;
    for (int d = -half; d <= half; ++d) s += gray[y * w + clampi(x + d, 0, w - 1)];
    rows[y * w + x] = s;
}

// mode 0: foreground is darker than the local mean by `constant` (a black border); mode 1: lighter than it by
// `constant` (a white border); mode 2: everything that is not dark - the hole inside a black frame, which is
// where an inverted marker sits.
__global__ void threshold(const u8* gray, const int* rows, int w, int h, int half, float constant, int light, u8* fg) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    int s = 0;
    for (int d = -half; d <= half; ++d) s += rows[clampi(y + d, 0, h - 1) * w + x];
    float mean = (float)s / (float)((2 * half + 1) * (2 * half + 1));
    float v = gray[y * w + x];
    fg[y * w + x] = light == 2 ? (v > mean - constant) : light == 1 ? (v >= mean + constant) : (v <= mean - constant);
}

// Labels, statistics and the candidate map, reset for a window.
__global__ void init_window(int n, int* parent, int* count, int* sx, int* sy, int* minx, int* maxx, int* miny,
                            int* maxy, int* cand_of_root) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    parent[i] = i;
    count[i] = sx[i] = sy[i] = 0;
    minx[i] = miny[i] = 0x3fffffff;
    maxx[i] = maxy[i] = -1;
    cand_of_root[i] = -1;
}

// One union-find round. *changed is set if two components were joined (so another round is needed).
__global__ void ccl_merge(const u8* fg, int* parent, int w, int h, int neighbours, int* changed) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h || !fg[y * w + x]) return;
    const int dx[4] = {1, 0, -1, 1}, dy[4] = {0, 1, 1, 1};  // the forward neighbours: 2 are 4-connected, 4 are 8
    int i = y * w + x;
    for (int k = 0; k < neighbours; ++k) {
        int xx = x + dx[k], yy = y + dy[k];
        if (xx < 0 || xx >= w || yy >= h || !fg[yy * w + xx]) continue;
        int a = find_root(parent, i), b = find_root(parent, yy * w + xx);
        if (a != b) {
            atomicMin(&parent[a > b ? a : b], a > b ? b : a);
            *changed = 1;
        }
    }
}

__global__ void ccl_flatten(const u8* fg, int* parent, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && fg[i]) parent[i] = find_root(parent, i);
}

// Size, centre sums and bounding box per component. Lanes of a warp that share a component first combine their
// values, and one of them does the atomics: a pixel at a time, a huge component would serialise on one address.
__global__ void stats(const u8* fg, const int* parent, int w, int h, int* count, int* sx, int* sy,
                      int* minx, int* maxx, int* miny, int* maxy) {
    __shared__ int shared_x[8][32], shared_y[8][32];
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    int thread = threadIdx.y * blockDim.x + threadIdx.x, warp = thread >> 5, lane = thread & 31;
    bool in = x < w && y < h && fg[y * w + x];
    int r = in ? parent[y * w + x] : -1;
    unsigned peers = __match_any_sync(0xffffffffu, r);  // the lanes with the same label (lanes outside: label -1)
    shared_x[warp][lane] = x;
    shared_y[warp][lane] = y;
    __syncwarp();
    if (!in || lane != __ffs(peers) - 1) return;  // one leader per label
    int c = 0, xs = 0, ys = 0, x0 = 0x3fffffff, x1 = -1, y0 = 0x3fffffff, y1 = -1;
    for (unsigned m = peers; m; m &= m - 1) {
        int l = __ffs(m) - 1, ox = shared_x[warp][l], oy = shared_y[warp][l];
        ++c; xs += ox; ys += oy;
        x0 = min(x0, ox); x1 = max(x1, ox); y0 = min(y0, oy); y1 = max(y1, oy);
    }
    atomicAdd(&count[r], c); atomicAdd(&sx[r], xs); atomicAdd(&sy[r], ys);
    atomicMin(&minx[r], x0); atomicMax(&maxx[r], x1); atomicMin(&miny[r], y0); atomicMax(&maxy[r], y1);
}

// Components that could be a marker's border: size, a bounding box of at least min_side and not too elongated.
__global__ void pick(const int* count, const int* minx, const int* maxx, const int* miny, const int* maxy, int n,
                     int amin, int amax, int min_side, int max_side, int max_cand, int* cand_of_root, int* cand_root,
                     int* n_cand) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int c = count[i];
    if (c < amin || c > amax) return;
    int bw = maxx[i] - minx[i] + 1, bh = maxy[i] - miny[i] + 1;
    if (bw < min_side || bh < min_side || bw > max_side || bh > max_side || bw * 3 < bh || bh * 3 < bw) return;
    // A marker's border and dark bits fill about 0.4 (turned 45 degrees) to 0.8 of its bounding box: a blob that
    // fills nearly all of it (the board, a plate) or very little of it (an outline, a scatter) is not one.
    float fill = (float)c / (float)(bw * bh);
    if (fill < 0.2f || fill > 0.9f) return;
    int k = atomicAdd(n_cand, 1);
    if (k >= max_cand) return;
    cand_of_root[i] = k;
    cand_root[k] = i;
}

// ---- corners: one block per candidate ------------------------------------------------------------------------
// One scan of the component's pixels finds the extreme pixel in each of NDIR directions (lowest index on ties, so
// every run agrees). A corner of a convex quad is the extreme in some direction, so the four corners are among
// those points: the quadrilateral of largest area through them (edge-extremes of a straight side cut it short).
#define NDIR 16

// Appends a quad (clockwise as the image is seen, convex, sides >= 8 px) to quads[]; light marks its polarity.
__global__ void corners(const u8* fg, const int* parent, int w, const int* cand_root, const int* n_cand,
                        const int* minx, const int* maxx, const int* miny, const int* maxy, const int* sx,
                        const int* sy, const int* count, int light, int* n_quads, float* quads, int* quad_light) {
    __shared__ float s_value[NDIR][BLOCK];
    __shared__ int s_index[NDIR][BLOCK];
    int k = blockIdx.x, t = threadIdx.x;
    if (k >= *n_cand) return;
    int root = cand_root[k];
    int x0 = minx[root], y0 = miny[root], x1 = maxx[root];
    int y1 = maxy[root];
    float cs[NDIR], sn[NDIR], best[NDIR];
    int where[NDIR];
#pragma unroll
    for (int d = 0; d < NDIR; ++d) {
        cs[d] = cosf(d * 0.39269908f); sn[d] = sinf(d * 0.39269908f);
        best[d] = -3.4e38f; where[d] = 0x7fffffff;
    }
    for (int y = y0; y <= y1; ++y)
        for (int x = x0 + t; x <= x1; x += BLOCK) {
            int i = y * w + x;
            if (!fg[i] || parent[i] != root) continue;
#pragma unroll
            for (int d = 0; d < NDIR; ++d) {
                float v = x * cs[d] + y * sn[d];
                if (v > best[d] || (v == best[d] && i < where[d])) { best[d] = v; where[d] = i; }
            }
        }
#pragma unroll
    for (int d = 0; d < NDIR; ++d) { s_value[d][t] = best[d]; s_index[d][t] = where[d]; }
    __syncthreads();
    for (int off = BLOCK / 2; off > 0; off >>= 1) {
        if (t < off)
            for (int d = 0; d < NDIR; ++d) {
                float a = s_value[d][t], b = s_value[d][t + off];
                int ia = s_index[d][t], ib = s_index[d][t + off];
                if (b > a || (b == a && ib < ia)) { s_value[d][t] = b; s_index[d][t] = ib; }
            }
        __syncthreads();
    }
    if (t != 0) return;
    float2 pt[NDIR];
    int m = 0;
    for (int d = 0; d < NDIR; ++d) {  // the distinct extreme pixels
        int i = s_index[d][0];
        if (i == 0x7fffffff) continue;
        bool seen = false;
        for (int j = 0; j < d; ++j) seen = seen || s_index[j][0] == i;
        if (!seen) pt[m++] = make_float2((float)(i % w), (float)(i / w));
    }
    if (m < 4) return;
    float2 centre = make_float2((float)sx[root] / count[root], (float)sy[root] / count[root]);
    float angle[NDIR];
    for (int i = 0; i < m; ++i) angle[i] = atan2f(pt[i].y - centre.y, pt[i].x - centre.x);
    for (int i = 1; i < m; ++i) {  // by angle: clockwise as the image is seen
        float2 p = pt[i];
        float a = angle[i];
        int j = i;
        while (j > 0 && angle[j - 1] > a) { pt[j] = pt[j - 1]; angle[j] = angle[j - 1]; --j; }
        pt[j] = p; angle[j] = a;
    }
    float best_area = 0.f;
    int pick[4] = {-1, -1, -1, -1};
    for (int a = 0; a < m; ++a)
        for (int b = a + 1; b < m; ++b)
            for (int c = b + 1; c < m; ++c)
                for (int e = c + 1; e < m; ++e) {
                    float area = (pt[a].x * pt[b].y - pt[b].x * pt[a].y) + (pt[b].x * pt[c].y - pt[c].x * pt[b].y) +
                                 (pt[c].x * pt[e].y - pt[e].x * pt[c].y) + (pt[e].x * pt[a].y - pt[a].x * pt[e].y);
                    if (area > best_area) { best_area = area; pick[0] = a; pick[1] = b; pick[2] = c; pick[3] = e; }
                }
    if (pick[0] < 0) return;
    float2 p[4];
    for (int c = 0; c < 4; ++c) p[c] = pt[pick[c]];
    for (int c = 0; c < 4; ++c) {
        float2 a = p[c], b = p[(c + 1) & 3], d = p[(c + 2) & 3];
        float ex = b.x - a.x, ey = b.y - a.y;
        if (ex * ex + ey * ey < 64.f || (b.x - a.x) * (d.y - b.y) - (b.y - a.y) * (d.x - b.x) <= 0.f) return;
    }
    int q = atomicAdd(n_quads, 1);
    if (q >= MAX_QUADS) return;
    for (int c = 0; c < 4; ++c) { quads[q * 8 + 2 * c] = p[c].x; quads[q * 8 + 2 * c + 1] = p[c].y; }
    quad_light[q] = light;
}

// One thread per (quad, side, sample): along the side's normal, the position where the mean grey level of the
// 3 px after it differs most from the 3 px before it (a parabola through the peak), or ok = 0 if it is weak. Boxes
// rather than a pixel-to-pixel slope, so that an out-of-focus edge (10 px wide and more) still shows.
__global__ void edge_points(const u8* gray, int w, int h, const float* quads, const int* n_quads, float2* out, int* ok) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int s = tid % EDGE_SAMPLES, e = (tid / EDGE_SAMPLES) % 4, c = tid / (EDGE_SAMPLES * 4);
    if (c >= *n_quads || c >= MAX_QUADS) return;
    ok[tid] = 0;
    float2 a = make_float2(quads[c * 8 + 2 * e], quads[c * 8 + 2 * e + 1]);
    int e1 = (e + 1) & 3;
    float2 b = make_float2(quads[c * 8 + 2 * e1], quads[c * 8 + 2 * e1 + 1]);
    float2 d = make_float2(b.x - a.x, b.y - a.y);
    float len = sqrtf(d.x * d.x + d.y * d.y);
    if (len < 4.f) return;
    float2 u = make_float2(d.x / len, d.y / len), n = make_float2(u.y, -u.x);
    float t = 0.12f + 0.76f * ((float)s + 0.5f) / (float)EDGE_SAMPLES;
    float2 p = make_float2(a.x + d.x * t, a.y + d.y * t);
    const float step = 0.5f;
    const int box = 6;                                  // samples in each box: 3 px
    float radius = fminf(fmaxf(0.04f * len, 2.f), 8.f);
    int K = (int)(radius / step), J = K + box;          // J <= 22
    float profile[2 * 22 + 1];
    for (int j = -J; j <= J; ++j) profile[j + J] = bilinear(gray, w, h, p.x + n.x * (j * step), p.y + n.y * (j * step));
    float difference[2 * 16 + 1];
    float best = 0.f;
    int bestk = 0;
    for (int k = -K; k <= K; ++k) {
        float before = 0.f, after = 0.f;
        for (int m = 1; m <= box; ++m) { before += profile[k - m + J]; after += profile[k + m + J]; }
        difference[k + K] = (after - before) / box;
        if (fabsf(difference[k + K]) > best) { best = fabsf(difference[k + K]); bestk = k; }
    }
    if (best < 10.f || bestk <= -K || bestk >= K) return;
    float m = fabsf(difference[bestk - 1 + K]), q = fabsf(difference[bestk + 1 + K]);
    float den = m - 2.f * best + q;
    float delta = fabsf(den) > 1e-6f ? fminf(fmaxf(0.5f * (m - q) / den, -1.f), 1.f) : 0.f;
    float o = (bestk + delta) * step;
    out[tid] = make_float2(p.x + n.x * o, p.y + n.y * o);
    ok[tid] = 1;
}

// Robust total-least-squares line through the ok points of one side: point and unit direction. False if too few.
__device__ bool fit_line(const float2* pts, const int* ok, float2* centre, float2* dir, float* rms, int* kept) {
    bool keep[EDGE_SAMPLES];
    for (int i = 0; i < EDGE_SAMPLES; ++i) keep[i] = ok[i] != 0;
    for (int pass = 0; pass < 3; ++pass) {
        int m = 0;
        float cx = 0.f, cy = 0.f;
        for (int i = 0; i < EDGE_SAMPLES; ++i) if (keep[i]) { ++m; cx += pts[i].x; cy += pts[i].y; }
        if (m < 5) return false;
        cx /= m; cy /= m;
        float sxx = 0.f, sxy = 0.f, syy = 0.f;
        for (int i = 0; i < EDGE_SAMPLES; ++i) if (keep[i]) {
            float dx = pts[i].x - cx, dy = pts[i].y - cy;
            sxx += dx * dx; sxy += dx * dy; syy += dy * dy;
        }
        float angle = 0.5f * atan2f(2.f * sxy, sxx - syy);
        *centre = make_float2(cx, cy);
        *dir = make_float2(cosf(angle), sinf(angle));
        float r[EDGE_SAMPLES];
        for (int i = 0; i < EDGE_SAMPLES; ++i) r[i] = fabsf(-(pts[i].x - cx) * dir->y + (pts[i].y - cy) * dir->x);
        float sorted[EDGE_SAMPLES];
        int n = 0;
        for (int i = 0; i < EDGE_SAMPLES; ++i) if (keep[i]) {  // insertion sort of the kept residuals
            int j = n++;
            while (j > 0 && sorted[j - 1] > r[i]) { sorted[j] = sorted[j - 1]; --j; }
            sorted[j] = r[i];
        }
        float limit = fmaxf(0.75f, 3.f * sorted[n / 2]);
        for (int i = 0; i < EDGE_SAMPLES; ++i) keep[i] = keep[i] && r[i] <= limit;
    }
    int m = 0;
    float sum = 0.f;
    for (int i = 0; i < EDGE_SAMPLES; ++i) if (keep[i]) {
        float r = -(pts[i].x - centre->x) * dir->y + (pts[i].y - centre->y) * dir->x;
        ++m; sum += r * r;
    }
    *kept = m;
    *rms = m ? sqrtf(sum / m) : 1e9f;
    return true;
}

// One thread per quad: its sides' lines -> refined corners (the rough ones if a side fails), and the 3x3 matrix
// taking the unit square to the quad (Heckbert's square-to-quadrilateral map).
__global__ void fit_quads(const float* quads, const int* n_quads, const float2* points, const int* ok,
                          float* refined, float* homographies, int* valid) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= *n_quads || q >= MAX_QUADS) return;
    float2 rough[4], fine[4], centre[4], dir[4];
    for (int c = 0; c < 4; ++c) rough[c] = fine[c] = make_float2(quads[q * 8 + 2 * c], quads[q * 8 + 2 * c + 1]);
    bool good = true;
    // Each side must be a straight edge: most samples found, and close to one line. A hole, a scatter of
    // specks or a rounded blob is not a marker, however its extreme pixels are arranged.
    for (int e = 0; e < 4; ++e) {
        float rms;
        int kept;
        float side = hypotf(rough[(e + 1) & 3].x - rough[e].x, rough[(e + 1) & 3].y - rough[e].y);
        good = good && fit_line(points + (q * 4 + e) * EDGE_SAMPLES, ok + (q * 4 + e) * EDGE_SAMPLES, &centre[e], &dir[e],
                                &rms, &kept) && kept >= 8 && rms <= 0.8f + 0.008f * side;  // blur and noise grow with size
    }
    valid[q] = good;
    if (good) {
        float2 moved[4];
        for (int c = 0; c < 4 && good; ++c) {  // corner c is where side c-1 meets side c
            int e0 = (c + 3) & 3;
            float det = dir[e0].x * dir[c].y - dir[e0].y * dir[c].x;
            if (fabsf(det) < 1e-3f) { good = false; break; }
            float dx = centre[c].x - centre[e0].x, dy = centre[c].y - centre[e0].y;
            float t = (dx * dir[c].y - dy * dir[c].x) / det;
            moved[c] = make_float2(centre[e0].x + t * dir[e0].x, centre[e0].y + t * dir[e0].y);
            good = fabsf(moved[c].x - rough[c].x) < 4.f && fabsf(moved[c].y - rough[c].y) < 4.f;
        }
        if (good) for (int c = 0; c < 4; ++c) fine[c] = moved[c];
    }
    for (int c = 0; c < 4; ++c) { refined[q * 8 + 2 * c] = fine[c].x; refined[q * 8 + 2 * c + 1] = fine[c].y; }
    float x0 = fine[0].x, y0 = fine[0].y, x1 = fine[1].x, y1 = fine[1].y, x2 = fine[2].x, y2 = fine[2].y,
          x3 = fine[3].x, y3 = fine[3].y;
    float sx = x0 - x1 + x2 - x3, sy = y0 - y1 + y2 - y3;
    float a, b, d, e, g = 0.f, hh = 0.f;
    if (fabsf(sx) < 1e-6f && fabsf(sy) < 1e-6f) {
        a = x1 - x0; b = x3 - x0; d = y1 - y0; e = y3 - y0;
    } else {
        float dx1 = x1 - x2, dx2 = x3 - x2, dy1 = y1 - y2, dy2 = y3 - y2, den = dx1 * dy2 - dx2 * dy1;
        g = (sx * dy2 - dx2 * sy) / den;
        hh = (dx1 * sy - sx * dy1) / den;
        a = x1 - x0 + g * x1; b = x3 - x0 + hh * x3; d = y1 - y0 + g * y1; e = y3 - y0 + hh * y3;
    }
    float* m = homographies + q * 9;
    m[0] = a; m[1] = b; m[2] = x0; m[3] = d; m[4] = e; m[5] = y0; m[6] = g; m[7] = hh; m[8] = 1.f;
}

// One thread per (quad, cell) of the 6x6 grid (the border and the 4x4 bits); each cell is the mean of 3x3 samples
// in its middle.
__global__ void sample_cells(const u8* gray, int w, int h, const float* H, const int* n_quads, float* cells) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int cell = tid % 36, c = tid / 36, cx = cell % 6, cy = cell / 6;
    if (c >= *n_quads || c >= MAX_QUADS) return;
    const float* m = H + c * 9;
    float sum = 0.f;
    for (int j = 0; j < 3; ++j)
        for (int i = 0; i < 3; ++i) {
            float u = (cx + 0.25f + 0.25f * i) / 6.f, v = (cy + 0.25f + 0.25f * j) / 6.f;
            float X = m[0] * u + m[1] * v + m[2], Y = m[3] * u + m[4] * v + m[5], Z = m[6] * u + m[7] * v + m[8];
            sum += bilinear(gray, w, h, X / Z, Y / Z);
        }
    cells[tid] = sum / 9.f;
}

// bits: 16 cells row-major, 1 = white, first row in the high bits. A quarter turn clockwise.
__device__ unsigned rotate_cw(unsigned bits) {
    unsigned r = 0;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)  // result[i][j] = bits[3 - j][i]
            r = (r << 1) | ((bits >> (15 - ((3 - j) * 4 + i))) & 1u);
    return r;
}

// One thread per quad: Otsu threshold of its 36 cell means, the border must be black, then the 16 bits against the
// dictionary in the four rotations (at most max_bits wrong). id = -1 if it is not a marker. The dictionary table may hold a
// second dictionary after `split` entries: its ids are reported as (entry - split + second_base).
__global__ void decode_quads(const float* cells, const int* quad_light, const int* n_quads,
                             const unsigned short* dictionary, int count, int split, int second_base, int max_bits, int max_border,
                             const int* valid, int* ids, int* shifts, int* errors) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q >= *n_quads || q >= MAX_QUADS) return;
    ids[q] = -1;
    if (!valid[q]) return;
    const float* v = cells + q * 36;
    float sorted[36];
    for (int i = 0; i < 36; ++i) {
        int j = i;
        while (j > 0 && sorted[j - 1] > v[i]) { sorted[j] = sorted[j - 1]; --j; }
        sorted[j] = v[i];
    }
    if (sorted[35] - sorted[0] < 30.f) return;
    float total = 0.f;
    for (int i = 0; i < 36; ++i) total += sorted[i];
    float below = 0.f, best = -1.f, threshold = sorted[0];
    for (int i = 1; i < 36; ++i) {  // the split between sorted[i-1] and sorted[i], by between-class variance
        below += sorted[i - 1];
        float mean_low = below / i, mean_high = (total - below) / (36 - i);
        float score = (float)i * (float)(36 - i) * (mean_high - mean_low) * (mean_high - mean_low);
        if (score > best) { best = score; threshold = 0.5f * (sorted[i - 1] + sorted[i]); }
    }
    int light = quad_light[q];
    bool white[36];
    for (int i = 0; i < 36; ++i) white[i] = (v[i] > threshold) != (light != 0);
    int border = 0;
    for (int i = 0; i < 6; ++i) border += white[i] + white[30 + i] + white[6 * i] + white[6 * i + 5];
    border -= white[0] + white[5] + white[30] + white[35];  // the corners were counted twice
    if (border > max_border) return;
    unsigned bits = 0;
    for (int r = 1; r < 5; ++r)
        for (int c = 1; c < 5; ++c) bits = (bits << 1) | (white[r * 6 + c] ? 1u : 0u);
    int best_id = -1, best_shift = 0, best_distance = max_bits + 1;
    unsigned grid = bits;
    // The grid is the marker turned `shift` quarters one way; turn it back, one quarter at a time.
    unsigned turned[4];
    turned[0] = grid;
    for (int s = 1; s < 4; ++s) turned[s] = rotate_cw(turned[s - 1]);
    for (int s = 0; s < 4; ++s) {
        // np.rot90(bits, -s) in the host's terms is s clockwise quarters
        for (int m = 0; m < count; ++m) {
            int distance = __popc(turned[s] ^ (unsigned)dictionary[m]);
            if (distance < best_distance) { best_distance = distance; best_id = m; best_shift = s; }
        }
    }
    if (best_id < 0) return;
    ids[q] = best_id < split ? best_id : best_id - split + second_base;
    shifts[q] = best_shift;
    errors[q] = best_distance + border;
}

// One thread per quad: a decoded quad is a detection unless another quad found the same marker with fewer errors
// (or equal and lower index). Corners go out in the marker's own order. result = id, errors, 4 x (x, y).
__global__ void finalize(const float* refined, const int* n_quads, const int* ids, const int* shifts,
                         const int* errors, int* n_results, float* results) {
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    int n = min(*n_quads, MAX_QUADS);
    if (q >= n || ids[q] < 0) return;
    const float* a = refined + q * 8;
    float cqx = 0.25f * (a[0] + a[2] + a[4] + a[6]), cqy = 0.25f * (a[1] + a[3] + a[5] + a[7]);
    float dq = hypotf(a[0] - a[4], a[1] - a[5]);
    for (int r = 0; r < n; ++r) {
        if (r == q || ids[r] < 0) continue;
        const float* b = refined + r * 8;
        float crx = 0.25f * (b[0] + b[2] + b[4] + b[6]), cry = 0.25f * (b[1] + b[3] + b[5] + b[7]);
        float dr = hypotf(b[0] - b[4], b[1] - b[5]);
        // a marker never contains another: a quad round a smaller decoded one is its margin or a misread
        if (hypotf(crx - cqx, cry - cqy) < 0.25f * dq && dr < 0.75f * dq) return;
        if (ids[r] == ids[q] && (errors[r] < errors[q] || (errors[r] == errors[q] && r < q))) return;
    }
    int slot = atomicAdd(n_results, 1);
    if (slot >= MAX_RESULTS) return;
    float* out = results + slot * 10;
    out[0] = (float)ids[q];
    out[1] = (float)errors[q];
    for (int t = 0; t < 4; ++t) {  // corner t of the marker is quad corner (t - shift) mod 4
        int c = (t - shifts[q] + 4) & 3;
        out[2 + 2 * t] = refined[q * 8 + 2 * c];
        out[3 + 2 * t] = refined[q * 8 + 2 * c + 1];
    }
}

}  // extern "C"
