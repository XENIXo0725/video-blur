// Маленький движок для модели лиц BlazeFace (вход 128×128). Собирается в WebAssembly, см. build.py
#include <wasm_simd128.h>
#define UP4(x) (((x) + 3) & ~3)
#define V(p) wasm_v128_load(p)
#define ADD wasm_f32x4_add
#define MUL wasm_f32x4_mul
#define MAX wasm_f32x4_max
#define ZERO wasm_f32x4_const(0, 0, 0, 0)
#define EXPORT(n) __attribute__((export_name(#n))) n

#define MAXW 131072
static float W[MAXW] __attribute__((aligned(16)));           // веса подряд, в порядке слоёв
static unsigned char IN[128 * 128 * 4];                      // картинка RGBA
static float P[2][66 * 66 * 48] __attribute__((aligned(16))); // слои до и после, с рамкой в 1 точку
static float SCORE[896], BOX[896 * 16];
static const float *w;

float *EXPORT(weights)(void) { return W; }
unsigned char *EXPORT(image)(void) { return IN; }
float *EXPORT(scores)(void) { return SCORE; }
float *EXPORT(boxes)(void) { return BOX; }

// слой n×n×c лежит с рамкой из нулей: строка (n + 2) * c
static inline float *at(float *p, int n, int c, int y, int x) { return p + ((y + 1) * (n + 2) + x + 1) * c; }
static void border(float *p, int n, int c) {
  int row = (n + 2) * c;
  for (int i = 0; i < row; i += 4) { wasm_v128_store(p + i, ZERO); wasm_v128_store(p + (n + 1) * row + i, ZERO); }
  for (int y = 1; y <= n; y++) for (int i = 0; i < c; i += 4) { wasm_v128_store(p + y * row + i, ZERO); wasm_v128_store(p + (y + 1) * row - c + i, ZERO); }
}

// первая свёртка 5×5 с шагом 2: 128×128×3 -> 64×64×24
static void first(float *out) {
  static float in[131][131][4] __attribute__((aligned(16)));
  for (int y = 0; y < 128; y++) for (int x = 0; x < 128; x++) for (int c = 0; c < 3; c++) in[y + 1][x + 1][c] = IN[(y * 128 + x) * 4 + c] / 127.5f - 1;
  for (int y = 0; y < 64; y++) for (int x = 0; x < 64; x++) {
    float *o = at(out, 64, 24, y, x);
    for (int b = 0; b < 24; b += 8) {
      const float *k = w + 24 + b * 75;
      v128_t s0 = V(w + b), s1 = V(w + b + 4);
      for (int i = 0; i < 5; i++) for (int j = 0; j < 5; j++) for (int c = 0; c < 3; c++, k += 8) {
        v128_t v = wasm_f32x4_splat(in[y * 2 + i][x * 2 + j][c]);
        s0 = ADD(s0, MUL(v, V(k))); s1 = ADD(s1, MUL(v, V(k + 4)));
      }
      wasm_v128_store(o + b, MAX(s0, ZERO)); wasm_v128_store(o + b + 4, MAX(s1, ZERO));
    }
  }
  w += 24 + 24 * 75;
  border(out, 64, 24);
}

// свёртка 1×1 по одной точке. Веса лежат блоками по 8 выходов
static inline void point(const float *in, int ci, const float *k, int co, float *res) {
  const float *bias = k; k += UP4(co);
  int o = 0;
  for (; o + 4 < UP4(co); o += 8) {
    v128_t a = V(bias + o), b = V(bias + o + 4);
    for (int i = 0; i < ci; i++, k += 8) { v128_t v = wasm_v128_load32_splat(in + i); a = ADD(a, MUL(v, V(k))); b = ADD(b, MUL(v, V(k + 4))); }
    wasm_v128_store(res + o, a); wasm_v128_store(res + o + 4, b);
  }
  if (o < UP4(co)) {
    v128_t a = V(bias + o);
    for (int i = 0; i < ci; i++, k += 4) a = ADD(a, MUL(wasm_v128_load32_splat(in + i), V(k)));
    wasm_v128_store(res + o, a);
  }
}

// блок BlazeFace: свёртка 3×3 по каналам, свёртка 1×1, сложение со входом, ReLU
static void block(float *in, float *out, int n, int ci, int co, int step) {
  int c = UP4(ci), q = UP4(co), m = n / step, row = (n + 2) * c, off = step == 2 ? 1 : 0;
  const float *bias = w, *k = w + c, *pw = w + c * 10;
  float t[96] __attribute__((aligned(16))), r[96] __attribute__((aligned(16)));
  for (int y = 0; y < m; y++) for (int x = 0; x < m; x++) {
    const float *p = at(in, n, c, y * step + off, x * step + off), *s = at(in, n, c, y * step, x * step);
    for (int i = 0; i < c; i += 4) {
      v128_t a = V(bias + i);
      for (int j = 0; j < 9; j++) a = ADD(a, MUL(V(p + (j / 3 - 1) * row + (j % 3 - 1) * c + i), V(k + j * c + i)));
      wasm_v128_store(t + i, a);
    }
    point(t, ci, pw, co, r);
    float *o = at(out, m, q, y, x);
    for (int i = 0; i < q; i += 4) {
      v128_t a = V(r + i);
      if (i < c) a = ADD(a, step == 1 ? V(s + i) : MAX(MAX(V(s + i), V(s + c + i)), MAX(V(s + row + i), V(s + row + c + i))));
      wasm_v128_store(o + i, MAX(a, ZERO));
    }
  }
  w = pw + q + ci * q;
  border(out, m, q);
}

static void head(float *in, int n, int ci, int co, float *res) {
  float r[96] __attribute__((aligned(16)));
  for (int y = 0; y < n; y++) for (int x = 0; x < n; x++) { point(at(in, n, ci, y, x), ci, w, co, r); for (int i = 0; i < co; i++) *res++ = r[i]; }
  w += UP4(co) + ci * UP4(co);
}

int EXPORT(run)(void) {
  static const unsigned char L[16][4] = {{64, 24, 24, 1}, {64, 24, 28, 1}, {64, 28, 32, 2}, {32, 32, 36, 1}, {32, 36, 42, 1}, {32, 42, 48, 2}, {16, 48, 56, 1}, {16, 56, 64, 1}, {16, 64, 72, 1}, {16, 72, 80, 1}, {16, 80, 88, 1}, {16, 88, 96, 2}, {8, 96, 96, 1}, {8, 96, 96, 1}, {8, 96, 96, 1}, {8, 96, 96, 1}};
  w = W;
  first(P[0]);
  int i = 0;
  for (; i < 11; i++) block(P[i & 1], P[~i & 1], L[i][0], L[i][1], L[i][2], L[i][3]);
  head(P[1], 16, 88, 2, SCORE); head(P[1], 16, 88, 32, BOX);
  for (; i < 16; i++) block(P[i & 1], P[~i & 1], L[i][0], L[i][1], L[i][2], L[i][3]);
  head(P[0], 8, 96, 6, SCORE + 512); head(P[0], 8, 96, 96, BOX + 512 * 16);
  return w - W; // сколько весов прочитано
}
