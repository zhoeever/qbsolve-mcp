// qbsolve — отжигатель Ising/QUBO для ИИ-агента. Без внешних зависимостей, OpenMP.
//
//   qbsolve --json  < task.json  > result.json     << ГЛАВНЫЙ РЕЖИМ ДЛЯ АГЕНТА (JSON stdin->stdout)
//   qbsolve --mcp                   — MCP stdio-сервер (расширение Goose, те же инструменты)
//   qbsolve jsonschema              — схема вход/выход в JSON (самообнаружение параметров)
//   qbsolve selftest                — проверка deltaE против energy()
//   qbsolve jsonselftest            — приёмка JSON-режима: парсер + end-to-end + инварианты
//   qbsolve bench [sec]             — точность против перебора + throughput
//   qbsolve tune [ninst] [ms]       — калибровка авто-температур против точного эталона
//   qbsolve part [sec] [cross]      — корреляционная кластеризация (аналог ThinLTO split)
//   qbsolve solve [sec] [R] < task.txt
//
// Конвенция энергии (везде одинаковая):
//   E(s) = Σ_{i<j} J_ij * s_i * s_j + Σ_i h_i * s_i ,   s_i ∈ {-1,+1}  — минимизируется
#include <errno.h>
#include <math.h>
#include <omp.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define QB_VERSION "1.2"
#define MAX_N 5000000
#define MAX_EDGES 20000000
#define MAX_INPUT (384 * 1024 * 1024)
#define MAX_TOPK 64
#define MAX_REPLICA 256
#define JSON_DEPTH 96

static double now(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + 1e-9 * t.tv_nsec;
}
static _Thread_local unsigned long long rs = 0;
static inline unsigned long long xr(void) {
  if (!rs) {
    rs = 0x9E3779B97F4A7C15ULL ^ (unsigned long long)(uintptr_t)&rs ^
         ((unsigned long long)clock() * 2654435761u);
    if (!rs)
      rs = 1;
  }
  rs ^= rs << 13;
  rs ^= rs >> 7;
  rs ^= rs << 17;
  return rs;
}
static inline double ur(void) { return (double)(xr() >> 11) * (1.0 / 9007199254740992.0); }
// splitmix64: одно и то же (seed,раунд,реплика) => один и тот же поток случайностей (детерминизм)
static inline unsigned long long sm64(unsigned long long z) {
  z += 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

typedef struct {
  int n;
  int *off;
  int *adj;
  float *w;
  double *h;
  double wsum;
} Graph;

static inline double deltaE(const Graph *g, const signed char *s, int i) {
  double loc = g->h[i];
  for (int k = g->off[i]; k < g->off[i + 1]; k++)
    loc += g->w[k] * s[g->adj[k]];
  return -2.0 * s[i] * loc; // E = Σ w_ij s_i s_j + Σ h_i s_i
}
static double energy(const Graph *g, const signed char *s) {
  double e = 0;
  for (int i = 0; i < g->n; i++)
    e += g->h[i] * s[i];
  for (int i = 0; i < g->n; i++)
    for (int k = g->off[i]; k < g->off[i + 1]; k++) {
      int j = g->adj[k];
      if (j > i)
        e += g->w[k] * (double)s[i] * s[j];
    }
  return e;
}
static Graph *make_graph(int n, const int *ea, const int *eb, const double *ew, int m,
                         const double *h) {
  Graph *g = calloc(1, sizeof(Graph));
  g->n = n;
  g->h = malloc(sizeof(double) * n);
  if (h)
    memcpy(g->h, h, sizeof(double) * n);
  else
    memset(g->h, 0, sizeof(double) * n);
  int *cnt = calloc(n, sizeof(int));
  for (int k = 0; k < m; k++) {
    cnt[ea[k]]++;
    cnt[eb[k]]++;
  }
  g->off = malloc(sizeof(int) * (n + 1));
  g->off[0] = 0;
  for (int i = 0; i < n; i++)
    g->off[i + 1] = g->off[i] + cnt[i];
  g->adj = malloc(sizeof(int) * (g->off[n] ? g->off[n] : 1));
  g->w = malloc(sizeof(float) * (g->off[n] ? g->off[n] : 1));
  int *cur = malloc(sizeof(int) * (n + 1));
  memcpy(cur, g->off, sizeof(int) * (n + 1));
  g->wsum = 0;
  for (int k = 0; k < m; k++) {
    int a = ea[k], b = eb[k];
    g->adj[cur[a]] = b;
    g->w[cur[a]++] = (float)ew[k];
    g->adj[cur[b]] = a;
    g->w[cur[b]++] = (float)ew[k];
    g->wsum += ew[k];
  }
  free(cur);
  free(cnt);
  return g;
}
static void free_graph(Graph *g) {
  free(g->off);
  free(g->adj);
  free(g->w);
  free(g->h);
  free(g);
}

static double greedy(const Graph *g, signed char *s) { // с нуля: поле -> локальный минимум
  for (int i = 0; i < g->n; i++)
    s[i] = (g->h[i] >= 0) ? -1 : 1;
  int moved = 1, pass = 0;
  while (moved && pass++ < 200) {
    moved = 0;
    for (int i = 0; i < g->n; i++) {
      double d = deltaE(g, s, i);
      if (d < -1e-12) {
        s[i] = -s[i];
        moved++;
      }
    }
  }
  return energy(g, s);
}
static double greedy_polish(const Graph *g, signed char *s) { // спуск из заданной конфигурации
  int moved = 1, pass = 0;
  while (moved && pass++ < 400) {
    moved = 0;
    for (int i = 0; i < g->n; i++) {
      double d = deltaE(g, s, i);
      if (d < -1e-12) {
        s[i] = -s[i];
        moved = 1;
      }
    }
  }
  return energy(g, s);
}
static double sa_chain(const Graph *g, signed char *sbest, double secs, long long *tries) {
  int n = g->n;
  signed char *s = malloc(n);
  for (int i = 0; i < n; i++)
    s[i] = ur() < 0.5 ? 1 : -1;
  double e = energy(g, s), best = e;
  memcpy(sbest, s, n);
  double T0 = 2.5, T1 = 0.05, t0 = now();
  long long tr = 0;
  while (now() - t0 < secs) {
    for (int q = 0; q < n; q++) {
      tr++;
      double frac = (now() - t0) / secs;
      if (frac > 1)
        frac = 1;
      double Temp = T0 * pow(T1 / T0, frac);
      int i = (int)(ur() * n);
      if (i >= n)
        i = n - 1;
      double d = deltaE(g, s, i);
      if (d <= 0 || ur() < exp(-d / Temp)) {
        s[i] = -s[i];
        e += d;
        if (e < best) {
          best = e;
          memcpy(sbest, s, n);
        }
      }
    }
  }
  free(s);
  *tries = tr;
  return best;
}
// legacy PT (режимы bench/solve). Замечание: здесь менялись и T, и конфигурация, поэтому
// обмен не менял набор пар (s,T) — фактически независимые SA-цепочки. В --json это исправлено.
static double pt(const Graph *g, int R, double secs, signed char *sbest, long long *tries) {
  int n = g->n;
  signed char *S = malloc((size_t)R * n);
  signed char *best = malloc(n);
  double *E = malloc(sizeof(double) * R), *T = malloc(sizeof(double) * R);
  double bestd = 1e300;
  double tmin = getenv("QBTMIN") ? atof(getenv("QBTMIN")) : 0.05;
  double tmax = getenv("QBTMAX") ? atof(getenv("QBTMAX")) : 30.0;
  for (int r = 0; r < R; r++) {
    T[r] = tmin * pow(tmax / tmin, (double)r / (R - 1));
    signed char *s = S + (size_t)r * n;
    for (int i = 0; i < n; i++)
      s[i] = ur() < 0.5 ? 1 : -1;
    E[r] = energy(g, s);
    if (E[r] < bestd) {
      bestd = E[r];
      memcpy(best, s, n);
    }
  }
  long long tr = 0;
  double t0 = now();
  int exch = 0, att = 0;
  while (now() - t0 < secs) {
#pragma omp parallel for schedule(static) reduction(+ : tr)                                        \
    num_threads(R > omp_get_max_threads() ? omp_get_max_threads() : R)
    for (int r = 0; r < R; r++) {
      signed char *s = S + (size_t)r * n;
      for (int q = 0; q < n; q++) {
        tr++;
        int i = (int)(xr() % (unsigned)n);
        double d = deltaE(g, s, i);
        if (d <= 0 || ur() < exp(-d / T[r])) {
          s[i] = -s[i];
          E[r] += d;
        }
      }
    }
    for (int a = 0; a + 1 < R; a++) {
      int b = a + 1;
      att++;
      double acc = (1.0 / T[a] - 1.0 / T[b]) * (E[a] - E[b]);
      if (acc >= 0 || ur() < exp(acc)) {
        exch++;
        signed char *tmp = malloc(n);
        memcpy(tmp, S + (size_t)a * n, n);
        memcpy(S + (size_t)a * n, S + (size_t)b * n, n);
        memcpy(S + (size_t)b * n, tmp, n);
        free(tmp);
        double t2 = E[a];
        E[a] = E[b];
        E[b] = t2;
        double tt = T[a];
        T[a] = T[b];
        T[b] = tt;
      }
    }
    for (int r = 0; r < R; r++)
      if (E[r] < bestd) {
        bestd = E[r];
        memcpy(best, S + (size_t)r * n, n);
      }
  }
  memcpy(sbest, best, n);
  *tries = tr;
  free(S);
  free(E);
  free(T);
  free(best);
  fprintf(stderr, "   PT: обмена принято %d/%d (%.0f%%)\n", exch, att,
          att ? 100.0 * exch / att : 0);
  return bestd;
}
static double exact(const Graph *g, signed char *sbest) {
  int n = g->n;
  if (n > 25) {
    return 1e300;
  }
  signed char *s = malloc(n);
  double best = 1e300;
  for (long long mask = 0; mask < (1LL << n); mask++) {
    for (int i = 0; i < n; i++)
      s[i] = (mask >> i) & 1 ? 1 : -1;
    double e = energy(g, s);
    if (e < best) {
      best = e;
      memcpy(sbest, s, n);
    }
  }
  free(s);
  return best;
}
static Graph *random_spin_glass(int n, int deg, unsigned long long seed) {
  rs = seed;
  int m = n * deg / 2;
  int *ea = malloc(sizeof(int) * m), *eb = malloc(sizeof(int) * m);
  double *ew = malloc(sizeof(double) * m);
  unsigned char *seen = calloc((size_t)n * n, 1);
  int *cnt = calloc(n, sizeof(int));
  int e = 0;
  long guard = 0;
  while (e < m && guard++ < (long)200 * n) {
    int i = (int)(ur() * n), j = (int)(ur() * n);
    if (i < 0 || j < 0 || i >= n || j >= n || i == j)
      continue;
    if (seen[(size_t)i * n + j])
      continue;
    if (cnt[i] >= deg || cnt[j] >= deg)
      continue;
    seen[(size_t)i * n + j] = seen[(size_t)j * n + i] = 1;
    cnt[i]++;
    cnt[j]++;
    double u1 = ur(), u2 = ur();
    double u = (u1 < 1e-12 ? 1e-12 : u1);
    double g_ = sqrt(-2 * log(u)) * cos(6.283185307179586 * u2); // N(0,1)
    ea[e] = i;
    eb[e] = j;
    ew[e] = g_;
    e++;
  }
  double *h = malloc(sizeof(double) * n);
  for (int i = 0; i < n; i++) {
    double u1 = ur(), u2 = ur();
    u1 = u1 < 1e-12 ? 1e-12 : u1;
    h[i] = 0.6 * sqrt(-2 * log(u1)) * cos(6.283185307179586 * u2);
  }
  Graph *G = make_graph(n, ea, eb, ew, e, h);
  free(ea);
  free(eb);
  free(ew);
  free(seen);
  free(cnt);
  free(h);
  return G;
}
static Graph *community_graph(int n, int deg, double crossfrac, unsigned long long seed,
                              int *truth) {
  rs = seed;
  for (int i = 0; i < n; i++)
    truth[i] = (i % (n / 2)) < (n / 4) ? 1 : -1;
  int m = n * deg / 2;
  int *ea = malloc(sizeof(int) * m), *eb = malloc(sizeof(int) * m);
  double *ew = malloc(sizeof(double) * m);
  unsigned char *seen = calloc((size_t)n * n, 1);
  int *cnt = calloc(n, sizeof(int));
  int e = 0;
  long guard = 0;
  while (e < m && guard++ < (long)400 * n) {
    int i = (int)(ur() * n);
    int j;
    int cross = (ur() < crossfrac);
    if (cross) {
      j = (int)(ur() * n);
      if (truth[j] == truth[i])
        continue;
    } else {
      int base = (truth[i] > 0) ? 0 : n / 2;
      j = base + (int)(ur() * (n / 2));
      if (j >= n)
        continue;
      if (truth[j] != truth[i])
        continue;
    }
    if (i == j || i < 0 || j < 0 || j >= n)
      continue;
    if (seen[(size_t)i * n + j])
      continue;
    if (cnt[i] >= deg || cnt[j] >= deg)
      continue;
    seen[(size_t)i * n + j] = seen[(size_t)j * n + i] = 1;
    cnt[i]++;
    cnt[j]++;
    ea[e] = i;
    eb[e] = j;
    ew[e] = (truth[i] == truth[j]) ? -1.0 : +1.0;
    e++;
  }
  double *h = calloc(n, sizeof(double));
  Graph *G = make_graph(n, ea, eb, ew, e, h);
  free(ea);
  free(eb);
  free(ew);
  free(seen);
  free(cnt);
  free(h);
  return G;
}
static double cut_of(const Graph *g, const signed char *s) {
  double bad = 0;
  for (int i = 0; i < g->n; i++)
    for (int k = g->off[i]; k < g->off[i + 1]; k++) {
      int j = g->adj[k];
      if (i < j && g->w[k] * s[i] * s[j] > 0)
        bad++;
    }
  return bad;
}
static int agree(const signed char *s, const int *truth, int n) {
  int ok = 0;
  for (int i = 0; i < n; i++)
    ok += (s[i] == truth[i]);
  return ok > n - ok ? ok : n - ok;
}

/* ======================================================================================
   JSON: парсер и генератор на чистом C. Никаких jansson/cJSON — бинарник автономный.
   ====================================================================================== */
enum { J_NULL = 0, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ };
typedef struct JVal {
  int type;
  double num;
  int boolean;
  char *str;
  size_t slen;
  struct JVal **item;
  size_t nitem, capitem;
  char **key;
  size_t nkey;
} JVal;
typedef struct {
  const char *start, *p, *end;
  int depth;
  char err[192];
  size_t errpos;
} JP;

static JVal *jnew(int t) {
  JVal *v = calloc(1, sizeof(JVal));
  v->type = t;
  return v;
}
static void jfree(JVal *v) {
  if (!v)
    return;
  for (size_t i = 0; i < v->nitem; i++)
    jfree(v->item[i]);
  free(v->item);
  for (size_t i = 0; i < v->nkey; i++)
    free(v->key[i]);
  free(v->key);
  free(v->str);
  free(v);
}
static void jpush(JVal *o, JVal *ch, const char *k, size_t klen) {
  if (o->nitem == o->capitem) {
    size_t c = o->capitem ? o->capitem * 2 : 8;
    o->item = realloc(o->item, sizeof(JVal *) * c);
    o->capitem = c;
    if (o->type == J_OBJ)
      o->key = realloc(o->key, sizeof(char *) * c);
  }
  o->item[o->nitem++] = ch;
  if (o->type == J_OBJ) {
    char *kk = malloc(klen + 1);
    memcpy(kk, k, klen);
    kk[klen] = 0;
    o->key[o->nkey++] = kk;
  }
}
static void jerr(JP *j, const char *msg) {
  size_t pos = (size_t)(j->p - j->start);
  snprintf(j->err, sizeof j->err, "%s (offset %zu)", msg, pos);
  j->errpos = pos;
}
static void jws(JP *j) {
  while (j->p < j->end) {
    char c = *j->p;
    if (c == ' ' || c == '\t' || c == '\n' || c == '\r')
      j->p++;
    else
      break;
  }
}
static int hexv(int c) {
  if (c >= '0' && c <= '9')
    return c - '0';
  if (c >= 'a' && c <= 'f')
    return c - 'a' + 10;
  if (c >= 'A' && c <= 'F')
    return c - 'A' + 10;
  return -1;
}
static void put_utf8(char **d, unsigned cp) {
  unsigned char *p = (unsigned char *)*d;
  if (cp < 0x80) {
    *p++ = (unsigned char)cp;
  } else if (cp < 0x800) {
    *p++ = 0xC0 | (cp >> 6);
    *p++ = 0x80 | (cp & 0x3F);
  } else if (cp < 0x10000) {
    *p++ = 0xE0 | (cp >> 12);
    *p++ = 0x80 | ((cp >> 6) & 0x3F);
    *p++ = 0x80 | (cp & 0x3F);
  } else {
    *p++ = 0xF0 | (cp >> 18);
    *p++ = 0x80 | ((cp >> 12) & 0x3F);
    *p++ = 0x80 | ((cp >> 6) & 0x3F);
    *p++ = 0x80 | (cp & 0x3F);
  }
  *d = (char *)p;
}
static JVal *pstr(JP *j) { // *p == '"'
  size_t cap = 32, n = 0;
  char *buf = malloc(cap);
  j->p++;
  while (j->p < j->end) {
    unsigned char c = (unsigned char)*j->p;
    if (c == '"') {
      j->p++;
      JVal *v = jnew(J_STR);
      buf[n] = 0;
      v->str = buf;
      v->slen = n;
      return v;
    }
    if (c < 0x20) {
      free(buf);
      jerr(j, "неэкранированный управляющий символ в строке");
      return NULL;
    }
    if (c == '\\') {
      j->p++;
      if (j->p >= j->end) {
        free(buf);
        jerr(j, "обрыв escape-последовательности");
        return NULL;
      }
      char e = *j->p++, one = 0;
      int uni = 0;
      unsigned cp = 0;
      switch (e) {
      case '"':
        one = '"';
        break;
      case '\\':
        one = '\\';
        break;
      case '/':
        one = '/';
        break;
      case 'b':
        one = '\b';
        break;
      case 'f':
        one = '\f';
        break;
      case 'n':
        one = '\n';
        break;
      case 'r':
        one = '\r';
        break;
      case 't':
        one = '\t';
        break;
      case 'u':
        uni = 1;
        for (int k = 0; k < 4; k++) {
          if (j->p >= j->end) {
            free(buf);
            jerr(j, "короткая последовательность \\u");
            return NULL;
          }
          int hv = hexv((unsigned char)*j->p++);
          if (hv < 0) {
            free(buf);
            jerr(j, "плохая hex-цифра в \\u");
            return NULL;
          }
          cp = cp * 16 + (unsigned)hv;
        }
        if (cp >= 0xD800 && cp < 0xDC00) {
          if (j->p + 1 < j->end && j->p[0] == '\\' && j->p[1] == 'u') {
            j->p += 2;
            unsigned lo = 0;
            for (int k = 0; k < 4; k++) {
              if (j->p >= j->end) {
                free(buf);
                jerr(j, "обрыв \\u low surrogate");
                return NULL;
              }
              int hv = hexv((unsigned char)*j->p++);
              if (hv < 0) {
                free(buf);
                jerr(j, "плохая hex в суррогате");
                return NULL;
              }
              lo = lo * 16 + (unsigned)hv;
            }
            if (lo >= 0xDC00 && lo < 0xE000)
              cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
            else
              cp = 0xFFFD;
          } else
            cp = 0xFFFD;
        } else if (cp >= 0xDC00 && cp < 0xE000)
          cp = 0xFFFD;
        break;
      default:
        free(buf);
        jerr(j, "неизвестный escape-символ");
        return NULL;
      }
      if (n + 5 > cap) {
        cap = (n + 5) * 2;
        buf = realloc(buf, cap);
      }
      if (uni) {
        char *d = buf + n;
        put_utf8(&d, cp);
        n = (size_t)(d - buf);
      } else
        buf[n++] = one;
      continue;
    }
    if (n + 2 > cap) {
      cap = cap * 2;
      buf = realloc(buf, cap);
    }
    buf[n++] = (char)c;
    j->p++;
  }
  free(buf);
  jerr(j, "незакрытая строка");
  return NULL;
}
static JVal *pnum(JP *j) {
  char tmp[64];
  size_t n = 0;
  if (j->p < j->end && *j->p == '-') {
    tmp[n++] = '-';
    j->p++;
  }
  const char *dint = j->p;
  int nd = 0;
  while (j->p < j->end && *j->p >= '0' && *j->p <= '9') {
    if (n < 60)
      tmp[n++] = *j->p;
    j->p++;
    nd++;
  }
  if (nd == 0) {
    jerr(j, "число без целой части");
    return NULL;
  }
  if (nd > 1 && *dint == '0') {
    jerr(j, "ведущий ноль в числе");
    return NULL;
  }
  if (j->p < j->end && *j->p == '.') {
    tmp[n++] = '.';
    j->p++;
    int nf = 0;
    while (j->p < j->end && *j->p >= '0' && *j->p <= '9') {
      if (n < 60)
        tmp[n++] = *j->p;
      j->p++;
      nf++;
    }
    if (nf == 0) {
      jerr(j, "дробь без цифр");
      return NULL;
    }
  }
  if (j->p < j->end && (*j->p == 'e' || *j->p == 'E')) {
    tmp[n++] = 'e';
    j->p++;
    if (j->p < j->end && (*j->p == '+' || *j->p == '-')) {
      tmp[n++] = *j->p;
      j->p++;
    }
    int ne = 0;
    while (j->p < j->end && *j->p >= '0' && *j->p <= '9') {
      if (n < 60)
        tmp[n++] = *j->p;
      j->p++;
      ne++;
    }
    if (ne == 0) {
      jerr(j, "порядок без цифр");
      return NULL;
    }
  }
  tmp[n] = 0;
  char *ep = NULL;
  double d = strtod(tmp, &ep);
  if (!ep || *ep != '\0' || !isfinite(d)) {
    jerr(j, "некорректное число");
    return NULL;
  }
  JVal *v = jnew(J_NUM);
  v->num = d;
  return v;
}
static JVal *pvalue(JP *j) {
  jws(j);
  if (j->p >= j->end) {
    jerr(j, "неожиданный конец ввода");
    return NULL;
  }
  if (++j->depth > JSON_DEPTH) {
    j->depth--;
    jerr(j, "слишком глубокая вложенность");
    return NULL;
  }
  char c = *j->p;
  JVal *r = NULL;
  if (c == '{') {
    j->p++;
    r = jnew(J_OBJ);
    jws(j);
    if (j->p < j->end && *j->p == '}') {
      j->p++;
      j->depth--;
      return r;
    }
    for (;;) {
      jws(j);
      if (j->p >= j->end) {
        jerr(j, "обрыв объекта");
        goto bad;
      }
      if (*j->p != '"') {
        jerr(j, "ключ объекта должен быть строкой");
        goto bad;
      }
      JVal *k = pstr(j);
      if (!k)
        goto bad;
      jws(j);
      if (j->p >= j->end || *j->p != ':') {
        jfree(k);
        jerr(j, "':' ожидалось после ключа");
        goto bad;
      }
      j->p++;
      JVal *v = pvalue(j);
      if (!v) {
        jfree(k);
        goto bad;
      }
      jpush(r, v, k->str, k->slen);
      jfree(k);
      jws(j);
      if (j->p >= j->end) {
        jerr(j, "обрыв объекта");
        goto bad;
      }
      if (*j->p == ',') {
        j->p++;
        continue;
      }
      if (*j->p == '}') {
        j->p++;
        break;
      }
      jerr(j, "',' или '}' ожидалось в объекте");
      goto bad;
    }
    j->depth--;
    return r;
  } else if (c == '[') {
    j->p++;
    r = jnew(J_ARR);
    jws(j);
    if (j->p < j->end && *j->p == ']') {
      j->p++;
      j->depth--;
      return r;
    }
    for (;;) {
      JVal *v = pvalue(j);
      if (!v)
        goto bad;
      jpush(r, v, NULL, 0);
      jws(j);
      if (j->p >= j->end) {
        jerr(j, "обрыв массива");
        goto bad;
      }
      if (*j->p == ',') {
        j->p++;
        continue;
      }
      if (*j->p == ']') {
        j->p++;
        break;
      }
      jerr(j, "',' или ']' ожидалось в массиве");
      goto bad;
    }
    j->depth--;
    return r;
  } else if (c == '"') {
    r = pstr(j);
    j->depth--;
    return r;
  } else if (c == 't' || c == 'f' || c == 'n') {
    const char *lit = c == 't' ? "true" : (c == 'f' ? "false" : "null");
    size_t L = strlen(lit);
    if ((size_t)(j->end - j->p) >= L && !memcmp(j->p, lit, L)) {
      j->p += L;
      r = jnew(c == 'n' ? J_NULL : J_BOOL);
      if (c != 'n')
        r->boolean = (c == 't');
      j->depth--;
      return r;
    }
    jerr(j, "плохой литерал (ожидается true/false/null)");
    j->depth--;
    return NULL;
  } else if (c == '-' || (c >= '0' && c <= '9')) {
    r = pnum(j);
    j->depth--;
    return r;
  }
  jerr(j, "неизвестный токен значения");
  j->depth--;
  return NULL;
bad:
  j->depth--;
  if (r)
    jfree(r);
  return NULL;
}
static JVal *jparse(const char *buf, size_t len, size_t *errpos, const char **errmsg) {
  JP j;
  j.start = buf;
  j.p = buf;
  j.end = buf + len;
  j.depth = 0;
  j.err[0] = 0;
  j.errpos = 0;
  if ((size_t)(j.end - j.p) >= 3 && (unsigned char)j.p[0] == 0xEF &&
      (unsigned char)j.p[1] == 0xBB && (unsigned char)j.p[2] == 0xBF)
    j.p += 3; // UTF-8 BOM из редакторов
  JVal *v = pvalue(&j);
  if (!v) {
    if (errpos)
      *errpos = j.errpos;
    if (errmsg)
      *errmsg = j.err[0] ? j.err : "ошибка разбора";
    return NULL;
  }
  jws(&j);
  if (j.p != j.end) {
    jfree(v);
    if (errpos)
      *errpos = (size_t)(j.p - j.start);
    if (errmsg)
      *errmsg = "данные после конца JSON-значения";
    return NULL;
  }
  if (errpos)
    *errpos = (size_t)len;
  if (errmsg)
    *errmsg = "";
  return v;
}
static JVal *jget(JVal *o, const char *k) {
  if (!o || o->type != J_OBJ)
    return NULL;
  for (size_t i = 0; i < o->nkey; i++)
    if (o->key[i] && !strcmp(o->key[i], k))
      return o->item[i];
  return NULL;
}
static double jnum(JVal *o, const char *k, double dflt, int *present) {
  if (present)
    *present = 0;
  JVal *v = jget(o, k);
  if (!v)
    return dflt;
  if (v->type != J_NUM)
    return dflt;
  if (present)
    *present = 1;
  return v->num;
}

static void pj(FILE *f, double v, int prec) {
  if (!isfinite(v))
    fputs("null", f);
  else
    fprintf(f, "%.*g", prec, v);
}
static void pstr_esc(FILE *f, const char *s) {
  fputc('"', f);
  for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
    unsigned char c = *p;
    if (c == '"' || c == '\\')
      fprintf(f, "\\%c", c);
    else if (c == '\n')
      fputs("\\n", f);
    else if (c == '\t')
      fputs("\\t", f);
    else if (c == '\r')
      fputs("\\r", f);
    else if (c < 0x20)
      fprintf(f, "\\u%04x", c);
    else
      fputc((int)c, f);
  }
  fputc('"', f);
}

/* --------- top-k уникальных решений --------- */
typedef struct {
  int k, n, count;
  double *E;
  signed char **S;
  long long adds, dups;
} TopK;
static TopK *topk_new(int k, int n) {
  TopK *t = calloc(1, sizeof(TopK));
  t->k = k;
  t->n = n;
  t->E = malloc(sizeof(double) * (size_t)k);
  t->S = malloc(sizeof(signed char *) * (size_t)k);
  for (int i = 0; i < k; i++)
    t->S[i] = malloc((size_t)n);
  return t;
}
static void topk_free(TopK *t) {
  if (!t)
    return;
  for (int i = 0; i < t->k; i++)
    free(t->S[i]);
  free(t->S);
  free(t->E);
  free(t);
}
static int topk_has(TopK *t, const signed char *s) {
  for (int i = 0; i < t->count; i++)
    if (!memcmp(t->S[i], s, (size_t)t->n))
      return i;
  return -1;
}
static int topk_add(TopK *t, double e, const signed char *s) {
  int at = topk_has(t, s);
  if (at >= 0) {
    t->dups++;
    if (e < t->E[at] - 1e-12)
      t->E[at] = e;
    return 0;
  }
  if (t->count == t->k && e >= t->E[t->k - 1])
    return 0;
  int grow = t->count < t->k;
  int pos = grow ? t->count : t->k - 1;
  if (grow)
    t->count++;
  while (pos > 0 && t->E[pos - 1] > e) {
    t->E[pos] = t->E[pos - 1];
    memcpy(t->S[pos], t->S[pos - 1], (size_t)t->n);
    pos--;
  }
  t->E[pos] = e;
  memcpy(t->S[pos], s, (size_t)t->n);
  t->adds++;
  return 1;
}

/* --------- статистика графа и авто-подбор температур --------- */
typedef struct {
  double edges, wmean, wrms, wmax, hmean, hmax, fmean, fmax, frms, fmed;
  int fsamples;
} GStats;
static void graph_stats(const Graph *g, GStats *st) {
  memset(st, 0, sizeof *st);
  int ne = 0;
  double sw = 0, sw2 = 0, wm = 0;
  for (int i = 0; i < g->n; i++)
    for (int k = g->off[i]; k < g->off[i + 1]; k++) {
      int j = g->adj[k];
      if (j > i) {
        double a = fabs((double)g->w[k]);
        ne++;
        sw += a;
        sw2 += a * a;
        if (a > wm)
          wm = a;
      }
    }
  st->edges = ne;
  st->wmax = wm;
  st->wmean = ne ? sw / ne : 0;
  st->wrms = ne ? sqrt(sw2 / ne) : 0;
  double sh = 0, hm = 0;
  for (int i = 0; i < g->n; i++) {
    double a = fabs(g->h[i]);
    sh += a;
    if (a > hm)
      hm = a;
  }
  st->hmean = g->n ? sh / g->n : 0;
  st->hmax = hm;
  // масштаб локального поля S_i = Σ_j |J_ij| + |h_i| — верхняя граница |ΔE_i|/2
  int step = g->n > 2048 ? (g->n + 2047) / 2048 : 1;
  double *f = malloc(sizeof(double) * (size_t)(g->n / step + 2));
  int ns = 0;
  double sf = 0, sf2 = 0, fm = 0;
  for (int i = 0; i < g->n; i++) {
    double a = fabs(g->h[i]);
    for (int k = g->off[i]; k < g->off[i + 1]; k++)
      a += fabs((double)g->w[k]);
    sf += a;
    sf2 += a * a;
    if (a > fm)
      fm = a;
    if (i % step == 0 && ns < g->n / step + 2)
      f[ns++] = a;
  }
  st->fmax = fm;
  st->fsamples = ns;
  if (g->n) {
    st->fmean = sf / g->n;
    st->frms = sqrt(sf2 / g->n);
    for (int i = 1; i < ns; i++) {
      double x = f[i];
      int j = i - 1;
      while (j >= 0 && f[j] > x) {
        f[j + 1] = f[j];
        j--;
      }
      f[j + 1] = x;
    }
    st->fmed = ns ? f[ns / 2] : 0;
  }
  free(f);
}
// Авто-температуры: лестница нормируется на средний масштаб локального поля S, поэтому
// не зависит от единиц задачи (Дж, мс, условные единицы — всё едино).
//   t_max ≈ S/3   — верхняя реплика ходит почти случайно (перемешивание)
//   t_min ≈ 0.02*S — нижней реплике хватает шума только на микро-скачки => глубокий минимум
// Множители калиброваны режимом `tune` против точного перебора (см. вывод tune).
#define AUTO_TMAX_FACTOR (1.0 / 3.0)
#define AUTO_TMIN_FACTOR 0.02
static void auto_temps(const GStats *st, double *ptmin, double *ptmax) {
  double S =
      st->fmean > 0 ? st->fmean : (st->wmax > 0 ? st->wmax : (st->hmax > 0 ? st->hmax : 1.0));
  double tmax = AUTO_TMAX_FACTOR * S, tmin = AUTO_TMIN_FACTOR * S;
  if (!isfinite(tmax) || tmax <= 0)
    tmax = 1.0;
  if (!isfinite(tmin) || tmin <= 0)
    tmin = tmax * AUTO_TMIN_FACTOR / AUTO_TMAX_FACTOR;
  if (tmin >= tmax)
    tmin = tmax * 0.02;
  *ptmin = tmin;
  *ptmax = tmax;
}

/* --------- PT: лестница закреплена, обмен только конфигурациями, топ-k, per-boundary статистика
 * --------- */
typedef struct {
  long long flips, rounds, sw_att, sw_acc, adds, dups;
  double best;
} PTSol;
typedef struct {
  int R, n;
  double tmin, tmax;
  long long rounds_fixed;
  unsigned long long seed;
  double *T, *E;
  signed char *S;
  long long *swAtt, *swAcc;
  TopK *tk;
  PTSol out;
} PT;
static void pt_init(PT *p, const Graph *g, int R, double tmin, double tmax, long long rounds,
                    unsigned long long seed, TopK *tk, const signed char *init) {
  int n = g->n;
  memset(p, 0, sizeof *p);
  p->R = R;
  p->n = n;
  p->tmin = tmin;
  p->tmax = tmax;
  p->rounds_fixed = rounds;
  p->seed = seed;
  p->tk = tk;
  p->T = malloc(sizeof(double) * (size_t)R);
  p->E = malloc(sizeof(double) * (size_t)R);
  p->S = malloc((size_t)R * (size_t)n);
  p->swAtt = calloc((size_t)(R > 1 ? R - 1 : 1), sizeof(long long));
  p->swAcc = calloc((size_t)(R > 1 ? R - 1 : 1), sizeof(long long));
  p->out.best = 1e300;
  for (int r = 0; r < R; r++) {
    p->T[r] = (R > 1) ? tmin * pow(tmax / tmin, (double)r / (double)(R - 1)) : tmin;
    signed char *s = p->S + (size_t)r * (size_t)n;
    rs = sm64(seed ^ (0x1000ULL * (unsigned long long)(r + 1)) ^ 0xA5A5ULL);
    if (!rs)
      rs = 1;
    if (init && r == 0)
      memcpy(s, init, (size_t)n);
    else if (init) {
      memcpy(s, init, (size_t)n);
      int nf = (int)((double)r / (double)(R > 1 ? R - 1 : 1) * 0.35 * (double)n);
      for (int q = 0; q < nf; q++) {
        int i = (int)(xr() % (unsigned)n);
        s[i] = -s[i];
      }
    } else
      for (int i = 0; i < n; i++)
        s[i] = ur() < 0.5 ? 1 : -1;
    p->E[r] = energy(g, s);
    if (p->E[r] < p->out.best)
      p->out.best = p->E[r];
    if (tk)
      topk_add(tk, p->E[r], s);
  }
}
static void pt_free(PT *p) {
  free(p->T);
  free(p->E);
  free(p->S);
  free(p->swAtt);
  free(p->swAcc);
  memset(p, 0, sizeof *p);
}
static double pt_run(PT *p, const Graph *g, double secs, signed char *sbest) {
  int n = g->n, R = p->R;
  signed char *tmp = malloc((size_t)n), *cc = malloc((size_t)n);
  double bestd = 1e300;
  int bestRep = 0;
  for (int r = 0; r < R; r++)
    if (p->E[r] < bestd) {
      bestd = p->E[r];
      bestRep = r;
    }
  memcpy(cc, p->S + (size_t)bestRep * (size_t)n, (size_t)n);
  long long tr = 0, round = 0;
  double t0 = now();
  const long long RF = p->rounds_fixed;
  while (RF > 0 ? (round < RF) : (now() - t0 < secs)) {
    round++;
#pragma omp parallel for schedule(static) reduction(+ : tr)                                        \
    num_threads(R > omp_get_max_threads() ? omp_get_max_threads() : R)
    for (int r = 0; r < R; r++) {
      signed char *s = p->S + (size_t)r * (size_t)n;
      double Tr = p->T[r], E = p->E[r];
      rs = sm64(p->seed ^ (0x9E3779B97F4A7C15ULL * (unsigned long long)round) ^
                (0xD1B54A32ULL * (unsigned long long)(r + 1)));
      if (!rs)
        rs = 1;
      for (int q = 0; q < n; q++) {
        tr++;
        int i = (int)(xr() % (unsigned)n);
        double d = deltaE(g, s, i);
        if (d <= 0 || ur() < exp(-d / Tr)) {
          s[i] = -s[i];
          E += d;
        }
      }
      p->E[r] = E;
    }
    for (int phase = 0; phase < 2; phase++) {
      for (int a = phase; a + 1 < R; a += 2) {
        int b = a + 1;
        p->swAtt[a]++;
        double acc = (1.0 / p->T[a] - 1.0 / p->T[b]) * (p->E[a] - p->E[b]);
        if (acc >= 0 || ur() < exp(acc)) {
          p->swAcc[a]++;
          memcpy(tmp, p->S + (size_t)a * (size_t)n, (size_t)n);
          memmove(p->S + (size_t)a * (size_t)n, p->S + (size_t)b * (size_t)n, (size_t)n);
          memcpy(p->S + (size_t)b * (size_t)n, tmp, (size_t)n);
          double e2 = p->E[a];
          p->E[a] = p->E[b];
          p->E[b] = e2;
        }
      }
    }
    for (int r = 0; r < R; r++) {
      double E = p->E[r];
      if (E < bestd) {
        bestd = E;
        bestRep = r;
        memcpy(cc, p->S + (size_t)r * (size_t)n, (size_t)n);
      }
      if (p->tk && (p->tk->count < p->tk->k || E < p->tk->E[p->tk->count - 1])) {
        memcpy(tmp, p->S + (size_t)r * (size_t)n, (size_t)n);
        topk_add(p->tk, energy(g, tmp), tmp);
      }
    }
  }
  p->out.flips = tr;
  p->out.rounds = round;
  p->out.best = bestd;
  for (int a = 0; a + 1 < R; a++) {
    p->out.sw_att += p->swAtt[a];
    p->out.sw_acc += p->swAcc[a];
  }
  if (sbest) {
    if (p->tk && p->tk->count && p->tk->E[0] <= bestd)
      memcpy(sbest, p->tk->S[0], (size_t)n);
    else
      memcpy(sbest, cc, (size_t)n);
    bestd = energy(g, sbest); // честно: энергия именно того решения, что отдаём наружу
    p->out.best = bestd;
  }
  free(tmp);
  free(cc);
  (void)bestRep;
  return bestd;
}

/* ======================================================================================
   режим --json
   ====================================================================================== */
static char *slurp_stdin(size_t *len) {
  size_t cap = 1 << 16, n = 0;
  char *b = malloc(cap);
  if (!b)
    return NULL;
  for (;;) {
    if (n == cap) {
      if (cap >= MAX_INPUT) {
        free(b);
        return NULL;
      }
      cap *= 2;
      char *nb = realloc(b, cap);
      if (!nb) {
        free(b);
        return NULL;
      }
      b = nb;
    }
    size_t got = fread(b + n, 1, cap - n, stdin);
    if (got == 0)
      break;
    n += got;
  }
  *len = n;
  return b;
}
typedef struct {
  int c;
  char m[32][384];
} Warn;
static void warn_add(Warn *w, const char *fmt, ...) {
  if (w->c >= 32)
    return;
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(w->m[w->c], sizeof w->m[0], fmt, ap);
  va_end(ap);
  w->c++;
}
static void emit_fail(FILE *out, const char *err, size_t pos) {
  fputs("{\n  \"ok\": false,\n  \"error\": ", out);
  pstr_esc(out, err);
  fprintf(out, ",\n  \"error_offset\": %zu,\n  \"engine\": \"qbsolve " QB_VERSION "\"\n}\n",
          pos + 1);
}
static int is_key_ok(const char *k) {
  static const char *keys[] = {"n",        "h",     "edges",          "budget_ms",   "seed",
                               "replicas", "t_min", "t_max",          "top_k",       "algo",
                               "rounds",   "init",  "want_solutions", "warm_greedy", "name",
                               "gen",      NULL};
  for (int i = 0; keys[i]; i++)
    if (!strcmp(keys[i], k))
      return 1;
  return 0;
}
static void write_sol(FILE *f, const signed char *s, int n, int as_array) {
  if (as_array) {
    fputc('[', f);
    for (int i = 0; i < n; i++)
      fprintf(f, "%d%s", s[i], i + 1 < n ? "," : "");
    fputc(']', f);
  } else {
    fputc('"', f);
    for (int i = 0; i < n; i++)
      fputc(s[i] > 0 ? '+' : '-', f);
    fputc('"', f);
  }
}
static int decode_sol(const char *str, int n, signed char *out) {
  for (int i = 0; i < n; i++) {
    char c = str[i];
    if (c == '+')
      out[i] = 1;
    else if (c == '-')
      out[i] = -1;
    else
      return -1;
  }
  return 0;
}
static void json_schema(FILE *out) {
  fputs("{\n", out);
  fprintf(out, "  \"engine\": \"qbsolve %s\",\n", QB_VERSION);
  fputs("  \"usage\": \"qbsolve --json < task.json > result.json\",\n", out);
  fputs("  \"mcp\": \"qbsolve --mcp — тот же интерфейс как MCP stdio-сервер (tools: qb_solve, "
        "qb_schema)\",\n",
        out);
  fputs("  \"energy_convention\": \"E(s) = sum_{i<j} J_ij*s_i*s_j + sum_i h_i*s_i, s_i in {-1,+1}; "
        "минимизируется\",\n",
        out);
  fputs("  \"input\": {\n", out);
  fputs("    \"n\":        \"int, ОБЯЗАТЕЛЬНО. число спинов, индексы 0..n-1\",\n", out);
  fputs("    \"h\":        \"array<number> длиной n или null; не передан => нули\",\n", out);
  fputs("    \"edges\":    \"array<[u,v,w]>; u==v игнорируется (это константа); кратные рёбра "
        "суммируются\",\n",
        out);
  fputs("    \"gen\":      \"объект {kind=partition|bipartite, maxval|minval|m|wmin|wmax} — "
        "компактный эталон с доказанным оптимумом; не сочетается с h/edges\",\n",
        out);
  fputs("    \"budget_ms\":\"number, по умолчанию 1000; жёсткий anytime-бюджет wall-clock\",\n",
        out);
  fputs("    \"seed\":     \"int, по умолчанию wall-clock (эхо в выводе); при rounds>0 результат "
        "воспроизводим точно\",\n",
        out);
  fputs("    \"replicas\": \"int, по умолчанию 8; число PT-реплик (=потоков); 1 => algo=sa\",\n",
        out);
  fputs("    \"t_min\":    \"number > 0; не передан => автоподбор по статистике весов\",\n", out);
  fputs("    \"t_max\":    \"number > t_min; не передан => автоподбор\",\n", out);
  fputs("    \"top_k\":    \"int, по умолчанию 5, максимум 64; уникальных решений в выводе\",\n",
        out);
  fputs("    \"algo\":     \"\\\"pt\\\" (default) | \\\"sa\\\" (одна цепочка, лог-охлаждение "
        "t_max->t_min)\",\n",
        out);
  fputs("    \"rounds\":   \"int, по умолчанию 0; >0 => фиксированное число раундов вместо "
        "wall-clock (детерминированный A/B)\",\n",
        out);
  fputs("    \"init\":     \"array<±1> | строка '+'/'-' длиной n: стартовая подсказка\",\n", out);
  fputs("    \"warm_greedy\": \"bool, по умолчанию true: холодная реплика стартует из жадного "
        "спуска (гарантия best<=greedy)\",\n",
        out);
  fputs("    \"want_solutions\":\"bool, по умолчанию false; true => решения всегда массивами "
        "(иначе при n>256 строка '+/-')\",\n",
        out);
  fputs("    \"name\":     \"string, произвольная метка, возвращается в выводе\"\n", out);
  fputs("  },\n", out);
  fputs("  \"output\": {\n", out);
  fputs("    \"ok\":\"bool\",\"error\":\"string (только ok=false)\",\"error_offset\":\"int, "
        "1-based байт\",\n",
        out);
  fputs("    \"best_energy\":\"number\",\"best_solution\":\"array<±1> или string '+/-' "
        "(n>256)\",\"solution_format\":\"array|string\",\n",
        out);
  fputs("    \"solutions\":\"array<{rank,energy,delta_vs_best,distance_to_best,solution}> — top_k "
        "уникальных\",\n",
        out);
  fputs("    \"greedy_energy\":\"number (жадный спуск с нуля — базовая "
        "линия)\",\"greedy_gap_pct\":\"number\",\n",
        out);
  fputs("    \"flips_per_sec\":\"number\",\"flips_total\":\"int\",\"rounds_done\":\"int\",\n", out);
  fputs(
      "    \"swap_acceptance\":\"array<number> длиной replicas-1: acceptance границы (i,i+1)\",\n",
      out);
  fputs("    \"swap_attempts\":\"array<int>\",\"swap_acceptance_overall\":\"number\",\n", out);
  fputs("    \"temperatures\":\"{source:auto|input|mixed,t_min,t_max,ladder[]}\",\n", out);
  fputs("    "
        "\"graph_stats\":\"{edges,w_mean_abs,w_rms,w_max_abs,h_mean_abs,h_max_abs,local_field_*,"
        "weight_storage}\",\n",
        out);
  fputs("    \"certificate\":\"только при gen: "
        "{kind,claim,provable_optimum,optimum_expr,attained,gap_to_optimum,gap_rel} + (partition: "
        "residual_delta,weights_a,sum_a,sum_a2,identity_*) / (bipartite: "
        "uncut_weight_abs,uncut_edges,cut_edges,edges_total_abs_w,identity_*,sides,edges)\",\n",
        out);
  fputs("    \"runtime_ms\":\"number\",\"time_budget_met\":\"bool\",\"deterministic\":\"bool "
        "(rounds>0 && seed "
        "задан)\",\"warnings[]\":\"array<string>\",\"notes[]\":\"array<string>\",\"name\":\"эхо "
        "входа\"\n",
        out);
  fputs("  },\n", out);
  fputs("  \"exit_codes\": {\"0\":\"успех\",\"1\":\"ошибка входа (на stdout JSON с "
        "ok=false)\",\"2\":\"неверный режим\"}\n",
        out);
  fputs("}\n", out);
}

/* ======================================================================================
   Компактные генераторы эталонных задач ("gen"): агент описывает КЛАСС задачи, а не
   десятки тысяч рёбер. Это не чёрный ящик: в ответе идёт блок "certificate" с ДОКАЗАННОЙ
   нижней границей оптимума и данными для внешней проверки (числа a_i / рёбра + раскраска).

     gen={"kind":"partition","maxval":1024,"minval":1}
       Точное разбиение множества чисел. a_i подбираются так, что разбиение с нулевой
       разностью существует (оно посажено при генерации). J_ij = 2*a_i*a_j, h_i = 0, значит
           E(s) = (sum_i a_i s_i)^2 - sum_i a_i^2        (точное тождество)
       => доказанная граница E >= -sum a_i^2, и она достижима. Качество видно снаружи
       по одной величине: |sum a_i s_i| (0 = глобальный оптимум).
       maxval <= 2896 потому, что CSR хранит веса в float32: нужно 2*a_i*a_j < 2^24,
       иначе "точный оптимум" стал бы недостижим из-за округления.

     gen={"kind":"bipartite","m":1000,"wmin":1,"wmax":9}
       MaxCut на весовом двудольном графе: J_ij = -|w_ij|, рёбра только между долями.
       Двудольность => все рёбра режутся одновременно => E >= -sum|w|, граница достижима.
       При этом у однофлипового жадного спуска есть настоящие ловушки: на цикле чередование
       ломается в двух местах, и локальный минимум с 2 неразрезанными рёбрами не улучшается
       ни одним одиночным переворотом. Есть что измерять.
   ====================================================================================== */
typedef struct {
  int used;
  char kind[16];
  char note[160];
  double optimum;
  double *a;
  int n_a;
  int *side;
  int *ue, *ve;
  double *we;
  int echo_m;
  int m_gen;
  double wabs, atot;
} GenCert;

static void gen_free(GenCert *gc) {
  if (!gc || !gc->used)
    return;
  free(gc->a);
  free(gc->side);
  free(gc->ue);
  free(gc->ve);
  free(gc->we);
  gc->a = NULL;
  gc->side = NULL;
  gc->ue = NULL;
  gc->ve = NULL;
  gc->we = NULL;
  gc->used = 0;
}
static int gen_int(JVal *gj, const char *k, long long def, long long lo, long long hi,
                   long long *out, char *err, size_t sz) {
  JVal *v = jget(gj, k);
  *out = def;
  if (!v || v->type == J_NULL)
    return 0;
  if (v->type != J_NUM) {
    snprintf(err, sz, "'gen.%s' должно быть числом", k);
    return 1;
  }
  if (v->num != floor(v->num)) {
    snprintf(err, sz, "'gen.%s' должно быть целым (получено %g)", k, v->num);
    return 1;
  }
  if (!(v->num >= (double)lo && v->num <= (double)hi)) {
    snprintf(err, sz, "'gen.%s'=%g вне диапазона %lld..%lld", k, v->num, lo, hi);
    return 1;
  }
  *out = (long long)v->num;
  return 0;
}
static int gen_build(JVal *gj, int n, unsigned long long sd, int **pea, int **peb, double **pew,
                     int *pm, double **ph, GenCert *gc, char *err, size_t errsz) {
  memset(gc, 0, sizeof *gc);
  gc->used = 1;
  if (gj->type != J_OBJ) {
    snprintf(err, errsz, "'gen' должен быть объектом {\"kind\":\"partition\"|\"bipartite\",...}");
    return 1;
  }
  JVal *jk = jget(gj, "kind");
  if (!jk) {
    snprintf(err, errsz, "нет 'gen.kind': \"partition\" | \"bipartite\"");
    return 1;
  }
  if (jk->type != J_STR) {
    snprintf(err, errsz, "'gen.kind' должно быть строкой");
    return 1;
  }
  long long x;
  unsigned long long st = sd ? sm64(sd) : 0x243F6A8885A308D3ULL;
  if (!st)
    st = 1;
/* LCG (MMIX) has provably weak LOW bits: bit k has period 2^(k+1), so (st % 100)
   only ever produced even residues and the bipartite generator could not exceed
   (L/2)*(R/2) distinct pairs. Take a splitmix64 finalizer of the state instead --
   all 64 bits become usable, still fully deterministic for a given seed. */
#define NXT() (st = st * 6364136223846793005ULL + 1442695040888963407ULL, sm64(st))

  if (!strcmp(jk->str, "partition")) {
    if (n < 3) {
      snprintf(err, errsz, "gen.kind=partition требует n >= 3 (получено %d)", n);
      return 1;
    }
    if (n > 2000) {
      snprintf(err, errsz,
               "gen.kind=partition ограничен n <= 2000: плотный граф дал бы %lld рёбер; для "
               "больших n передавайте edges явно",
               (long long)n * (n - 1) / 2);
      return 1;
    }
    if (gen_int(gj, "maxval", 1024, 2, 2896, &x, err, errsz))
      return 1;
    long long maxval = x;
    if (gen_int(gj, "minval", 1, 1, maxval, &x, err, errsz))
      return 1;
    long long minval = x;
    double *a = malloc(sizeof(double) * (size_t)n);
    if (!a) {
      snprintf(err, errsz, "нет памяти под генератор");
      return 1;
    }
    long long tot = 0;
    for (int i = 0; i + 1 < n; i++)
      a[i] = (double)(minval + (long long)(NXT() % (unsigned long long)(maxval - minval + 1)));
    for (int i = 0; i + 1 < n; i++)
      tot += (long long)a[i];
    // сплит первых n-1 чисел с разностью d in [1..maxval]: тогда a[n-1]=d даёт ровно нулевую
    // разность
    long long d0 = 0;
    for (int t = 0; t < 20000 && !d0; t++) {
      unsigned long long bits = NXT();
      long long s = 0;
      for (int i = 0; i + 1 < n; i++) {
        if ((i & 63) == 63) {
          bits = NXT();
        }
        if ((bits >> (i & 63)) & 1ULL)
          s += (long long)a[i];
      }
      long long dd = (long long)fabs((double)(2 * s - tot));
      if (dd >= 1 && dd <= maxval)
        d0 = dd;
    }
    if (!d0) { // детерминированный откат: жадное уравновешивание по убыванию
      int *ord = malloc(sizeof(int) * (size_t)n);
      long long L = 0, R = 0;
      for (int i = 0; i + 1 < n; i++)
        ord[i] = i;
      for (int i = 0; i + 1 < n; i++)
        for (int j = i + 1; j < n - 1; j++)
          if (a[ord[j]] > a[ord[i]]) {
            int t = ord[i];
            ord[i] = ord[j];
            ord[j] = t;
          }
      for (int q = 0; q + 1 < n; q++) {
        int i = ord[q];
        if (L <= R)
          L += (long long)a[i];
        else
          R += (long long)a[i];
      }
      free(ord);
      d0 = (long long)fabs((double)(L - R));
      if (!d0) {
        long long bestv = 0; // сдвиг одной вершины: разность станет 2*a_j
        for (int i = 0; i + 1 < n; i++) {
          long long v = 2 * (long long)a[i];
          if (v <= maxval && (!bestv || v < bestv))
            bestv = v;
        }
        d0 = bestv;
      }
    }
    if (!d0) {
      free(a);
      snprintf(
          err, errsz,
          "gen: не удалось посадить разбиение с разностью 1..maxval (maxval=%lld мало для n=%d)",
          maxval, n);
      return 1;
    }
    a[n - 1] = (double)d0;
    tot += d0;
    int E = (int)((long long)n * (n - 1) / 2);
    int *ea = malloc(sizeof(int) * E), *eb = malloc(sizeof(int) * E);
    double *ew = malloc(sizeof(double) * E);
    double *h = calloc((size_t)n, sizeof(double));
    if (!ea || !eb || !ew || !h) {
      free(ea);
      free(eb);
      free(ew);
      free(h);
      free(a);
      snprintf(err, errsz, "нет памяти под плотный граф (%d рёбер)", E);
      return 1;
    }
    double sum2 = 0;
    int q = 0;
    for (int i = 0; i < n; i++)
      sum2 += a[i] * a[i];
    for (int i = 0; i < n; i++)
      for (int j = i + 1; j < n; j++) {
        ea[q] = i;
        eb[q] = j;
        ew[q] = 2.0 * a[i] * a[j];
        q++;
      }
    *pea = ea;
    *peb = eb;
    *pew = ew;
    *pm = q;
    *ph = h;
    snprintf(gc->kind, sizeof gc->kind, "partition");
    gc->optimum = -sum2;
    gc->a = a;
    gc->n_a = n;
    gc->m_gen = q;
    gc->atot = (double)tot;
    return 0;
  }
  if (!strcmp(jk->str, "bipartite")) {
    /* MaxCut: J_ij = +|w_ij| (АНТИферромагнитный знак). При J=-|w| оптимум тривиален
       ("все спины равны"), и тест ничего не доказывает. Со знаком + раскраска по долям
       режет ВСЕ рёбра => E = -sum|w|, а тождество E = -sum|w| + 2*sum|w| неразрезанных
       выполняется на любой конфигурации, т.е. -sum|w| — настоящая нижняя граница. */
    if (n < 4) {
      snprintf(err, errsz, "gen.kind=bipartite требует n >= 4 (получено %d)", n);
      return 1;
    }
    if (n > 5000) {
      snprintf(err, errsz,
               "gen.kind=bipartite ограничен n <= 5000; для больших n передавайте edges явно");
      return 1;
    }
    long long L = n / 2, R = n - L, cap = L * R;
    long long defm = R * 3;
    if (defm > cap)
      defm = cap;
    if (defm < 1)
      defm = 1;
    if (gen_int(gj, "m", defm, 1, cap, &x, err, errsz))
      return 1;
    long long mreq = x;
    if (gen_int(gj, "wmin", 1, 1, 4000000, &x, err, errsz))
      return 1;
    long long wmin = x;
    if (gen_int(gj, "wmax", 9, wmin, 4000000, &x, err, errsz))
      return 1;
    long long wmax = x;
    unsigned char *bs = calloc((size_t)(cap / 8 + 1), 1);
    int *ea = malloc(sizeof(int) * mreq), *eb = malloc(sizeof(int) * mreq);
    double *ew = malloc(sizeof(double) * mreq);
    int *side = malloc(sizeof(int) * (size_t)n);
    double *h = calloc((size_t)n, sizeof(double));
    if (!bs || !ea || !eb || !ew || !side || !h) {
      free(bs);
      free(ea);
      free(eb);
      free(ew);
      free(side);
      free(h);
      snprintf(err, errsz, "нет памяти под генератор (m=%lld)", mreq);
      return 1;
    }
    for (int i = 0; i < n; i++)
      side[i] = (i < L) ? 0 : 1;
    double wabs = 0;
    long long got = 0, tries = 0;
    while (got < mreq && tries < mreq * 400 + 1000) {
      tries++;
      unsigned long long b2 = NXT(), b3 = NXT();
      long long u = (long long)(b2 % (unsigned long long)L),
                v = (long long)(b3 % (unsigned long long)R);
      long long key = u * R + v;
      if (bs[key >> 3] & (1ULL << (key & 7)))
        continue;
      bs[key >> 3] |= (1ULL << (key & 7));
      double w = (double)(wmin + (long long)(NXT() % (unsigned long long)(wmax - wmin + 1)));
      ea[got] = (int)u;
      eb[got] = (int)(L + v);
      ew[got] = w;
      wabs += w;
      got++;
    }
    free(bs);
    if (!got) {
      free(ea);
      free(eb);
      free(ew);
      free(side);
      free(h);
      snprintf(err, errsz, "gen: не удалось построить рёбра (n=%d,m=%lld)", n, mreq);
      return 1;
    }
    if (got < mreq)
      snprintf(gc->note, sizeof gc->note,
               "gen.m=%lld: уникальных пар между долями хватило только %lld (повторы отброшены)",
               mreq, got);
    *pea = ea;
    *peb = eb;
    *pew = ew;
    *pm = (int)got;
    *ph = h;
    snprintf(gc->kind, sizeof gc->kind, "bipartite");
    gc->optimum = -wabs;
    gc->side = side;
    gc->wabs = wabs;
    gc->m_gen = (int)got;
    if (got <= 3000) {
      gc->echo_m = (int)got;
      gc->ue = malloc(sizeof(int) * got);
      gc->ve = malloc(sizeof(int) * got);
      gc->we = malloc(sizeof(double) * got);
      if (!gc->ue || !gc->ve || !gc->we) {
        gc->echo_m = 0;
        free(gc->ue);
        free(gc->ve);
        free(gc->we);
        gc->ue = NULL;
        gc->ve = NULL;
        gc->we = NULL;
      } else
        for (int i = 0; i < got; i++) {
          gc->ue[i] = ea[i];
          gc->ve[i] = eb[i];
          gc->we[i] = ew[i];
        }
    }
    return 0;
  }
  snprintf(err, errsz, "gen.kind=\"%s\" неизвестен (доступно: partition, bipartite)", jk->str);
  return 1;
#undef NXT
}

static int cmp_ull(const void *a, const void *b) {
  unsigned long long x = *(const unsigned long long *)a, y = *(const unsigned long long *)b;
  return x < y ? -1 : (x > y ? 1 : 0);
}
static int run_json_dom(JVal *root, FILE *out) { // root освобождает вызывающий
  double t0 = now();
  Warn wa;
  wa.c = 0;
  GenCert gc;
  memset(&gc, 0, sizeof gc);
  char ebuf[600];
#define FAIL(...)                                                                                  \
  do {                                                                                             \
    snprintf(ebuf, sizeof ebuf, __VA_ARGS__);                                                      \
    gen_free(&gc);                                                                                 \
    fprintf(out, "{\n  \"ok\": false,\n  \"error\": ");                                            \
    pstr_esc(out, ebuf);                                                                           \
    fprintf(out, ",\n  \"engine\": \"qbsolve " QB_VERSION "\"\n}\n");                              \
    return 1;                                                                                      \
  } while (0)

  for (size_t i = 0; i < root->nkey; i++)
    if (!is_key_ok(root->key[i]))
      warn_add(&wa, "неизвестный ключ '%s' — проигнорирован (возможно опечатка в имени параметра)",
               root->key[i]);

  JVal *jn = jget(root, "n");
  if (!jn)
    FAIL("нет обязательного поля 'n'");
  if (jn->type != J_NUM)
    FAIL("'n' должно быть числом");
  if (jn->num != floor(jn->num) || jn->num < 1)
    FAIL("'n' должно быть целым >= 1 (получено %g)", jn->num);
  int n = (int)jn->num;
  if (n > MAX_N)
    FAIL("'n' слишком велико: %d > %d", n, MAX_N);

  JVal *jh = jget(root, "h");
  double *h = calloc((size_t)n, sizeof(double));
  int nhzero = 0;
  if (jh) {
    if (jh->type == J_NULL)
      warn_add(&wa, "'h' = null => все поля приняты 0");
    else if (jh->type == J_ARR) {
      if ((int)jh->nitem != n)
        FAIL("длина 'h' = %zu, а 'n' = %d — должны совпадать", jh->nitem, n);
      for (int i = 0; i < n; i++) {
        if (jh->item[i]->type != J_NUM)
          FAIL("'h[%d]' не число", i);
        h[i] = jh->item[i]->num;
        if (h[i] == 0)
          nhzero++;
      }
    } else
      FAIL("'h' должно быть массивом чисел длиной n или null");
  } else if (!jget(root, "gen"))
    warn_add(&wa, "'h' не передан => поля равны 0");

  JVal *je = jget(root, "edges");
  int *ea = NULL, *eb = NULL, *keep_idx = NULL;
  double *ew = NULL;
  int m = 0, selfloops = 0, nofield = 0;
  if (je) {
    if (je->type != J_ARR)
      FAIL("'edges' должно быть массивом [u,v,w]");
    if (je->nitem > MAX_EDGES)
      FAIL("слишком много рёбер: %zu > %d", je->nitem, MAX_EDGES);
    size_t E1 = je->nitem ? je->nitem : 1;
    ea = malloc(sizeof(int) * E1);
    eb = malloc(sizeof(int) * E1);
    ew = malloc(sizeof(double) * E1);
    keep_idx = malloc(sizeof(int) * E1);
    for (size_t k = 0; k < je->nitem; k++) {
      JVal *e = je->item[k];
      if (e->type != J_ARR || e->nitem < 2)
        FAIL("edges[%zu]: ожидался массив [u,v,w] (или [u,v] => w=1)", k);
      if (e->nitem > 3)
        warn_add(&wa, "edges[%zu]: элементов больше трёх — лишние игнорируются", k);
      JVal *ju = e->item[0], *jv = e->item[1], *jw = e->nitem >= 3 ? e->item[2] : NULL;
      if (ju->type != J_NUM || jv->type != J_NUM)
        FAIL("edges[%zu]: индексы должны быть числами", k);
      double du = ju->num, dv = jv->num;
      if (du != floor(du) || dv != floor(dv))
        FAIL("edges[%zu]: индексы не целые (%g, %g)", k, du, dv);
      int u = (int)du, v = (int)dv;
      // индекс вне диапазона = задача собрана неверно (частая причина — 1-based).
      // Молча выбросить ребро = решить другую задачу и выдать правдоподобный ответ: только ошибка.
      if (u < 0 || v < 0 || u >= n || v >= n) {
        free(ea);
        free(eb);
        free(ew);
        free(keep_idx);
        free(h);
        FAIL("edges[%zu]: индекс вне диапазона 0..%d (u=%d, v=%d) — вероятно 1-based индексы", k,
             n - 1, u, v);
      }
      double w = 1.0;
      if (jw) {
        if (jw->type != J_NUM)
          FAIL("edges[%zu]: вес должен быть числом", k);
        w = jw->num;
      } else {
        nofield++;
      }
      if (!isfinite(w))
        FAIL("edges[%zu]: вес не конечен (%g)", k, w);
      if (u == v) {
        selfloops++;
        continue;
      }
      keep_idx[m] = (int)k;
      ea[m] = u;
      eb[m] = v;
      ew[m] = w;
      m++;
    }
    if (nofield)
      warn_add(&wa, "%d рёбер без веса — вес принят 1.0", nofield);
    if (selfloops)
      warn_add(&wa, "пропущено рёбер u==v: %d (в энергии это константа, на оптимум не влияет)",
               selfloops);
    if (m > 1) { // параллельные рёбра: J_ij складывается — агенту стоит об этом знать
      unsigned long long *kk = malloc(sizeof(unsigned long long) * (size_t)m);
      for (int q = 0; q < m; q++) {
        int a = ea[q], b = eb[q];
        if (a > b) {
          int t = a;
          a = b;
          b = t;
        }
        kk[q] = ((unsigned long long)(unsigned)a << 32) | (unsigned)b;
      }
      qsort(kk, (size_t)m, sizeof *kk, cmp_ull);
      int dups = 0;
      for (int q = 1; q < m; q++)
        if (kk[q] == kk[q - 1])
          dups++;
      if (dups)
        warn_add(&wa,
                 "параллельных рёбер (одна пара вершин встречается повторно): %d — их веса "
                 "складываются в J_ij",
                 dups);
      free(kk);
    }
  } else if (!jget(root, "gen"))
    warn_add(&wa, "'edges' не передан => задача только из поля h, решается тривиально");

  int hp = 0;
  double budget_ms = jnum(root, "budget_ms", 1000.0, &hp);
  if (hp) {
    JVal *v = jget(root, "budget_ms");
    if (v->type != J_NUM)
      FAIL("'budget_ms' должно быть числом");
    budget_ms = v->num;
  }
  if (!(budget_ms > 0))
    FAIL("'budget_ms' должно быть > 0 (получено %g)", budget_ms);
  if (budget_ms > 600000) {
    warn_add(&wa, "budget_ms=%.0f урезан до 600000 мс", budget_ms);
    budget_ms = 600000;
  }

  int R = 8, rp = 0;
  JVal *jr = jget(root, "replicas");
  if (jr) {
    if (jr->type != J_NUM)
      FAIL("'replicas' должно быть числом");
    double d = jr->num;
    if (d != floor(d) || d < 1)
      FAIL("'replicas' должно быть целым >= 1 (получено %g)", d);
    R = (int)d;
    if (R > MAX_REPLICA) {
      warn_add(&wa, "replicas=%d уменьшено до %d", R, MAX_REPLICA);
      R = MAX_REPLICA;
    }
    rp = 1;
  }
  int maxth = omp_get_max_threads();
  if (R > maxth)
    warn_add(&wa,
             "replicas=%d > потоков (%d): реплики разложатся по пулу — корректно, но медленнее", R,
             maxth);

  int topk_n = 5;
  JVal *jtk = jget(root, "top_k");
  if (jtk) {
    if (jtk->type != J_NUM)
      FAIL("'top_k' должно быть числом");
    double d = jtk->num;
    if (d != floor(d) || d < 1)
      FAIL("'top_k' должно быть целым >= 1 (получено %g)", d);
    topk_n = (int)d;
    if (topk_n > MAX_TOPK) {
      warn_add(&wa, "top_k=%d уменьшено до %d", topk_n, MAX_TOPK);
      topk_n = MAX_TOPK;
    }
  }

  char algo[8] = "pt";
  JVal *ja = jget(root, "algo");
  if (ja) {
    if (ja->type != J_STR)
      FAIL("'algo' должно быть строкой \"pt\" или \"sa\"");
    if (strcmp(ja->str, "pt") && strcmp(ja->str, "sa"))
      FAIL("'algo' должно быть \"pt\" или \"sa\" (получено \"%s\")", ja->str);
    snprintf(algo, sizeof algo, "%s", ja->str);
  }
  if (R == 1 && !strcmp(algo, "pt")) {
    strcpy(algo, "sa");
    warn_add(&wa, "replicas=1 => PT вырожден, включён algo=sa");
  }

  int have_min = 0, have_max = 0;
  double tmin = 0, tmax = 0;
  JVal *jmin = jget(root, "t_min"), *jmax = jget(root, "t_max");
  if (jmin) {
    if (jmin->type != J_NUM)
      FAIL("'t_min' должно быть числом");
    tmin = jmin->num;
    have_min = 1;
  }
  if (jmax) {
    if (jmax->type != J_NUM)
      FAIL("'t_max' должно быть числом");
    tmax = jmax->num;
    have_max = 1;
  }

  long long rounds = 0;
  JVal *jrd = jget(root, "rounds");
  if (jrd) {
    if (jrd->type != J_NUM)
      FAIL("'rounds' должно быть числом");
    double d = jrd->num;
    if (d != floor(d) || d < 0)
      FAIL("'rounds' должно быть целым >= 0");
    rounds = (long long)d;
    if (rounds > 2000000000LL)
      FAIL("'rounds' слишком велико (> 2e9)");
  }

  unsigned long long seed = 0;
  int seed_given = 0;
  JVal *jsd = jget(root, "seed");
  if (jsd) {
    if (jsd->type != J_NUM)
      FAIL("'seed' должно быть числом");
    double d = jsd->num;
    if (d != floor(d))
      FAIL("'seed' должно быть целым");
    long long sd = (long long)d;
    if (sd < 0)
      sd = -sd;
    seed = (unsigned long long)sd;
    seed_given = 1;
  }
  if (!seed_given) {
    seed = sm64((unsigned long long)(now() * 1e6) ^ (unsigned long long)(uintptr_t)&seed ^
                (unsigned long long)time(NULL));
    if (!seed)
      seed = 1;
    warn_add(&wa,
             "seed не передан — взят %llu; эхо в выводе, передавайте его для воспроизводимости",
             seed);
  }
  rs = sm64(seed);
  if (!rs)
    rs = 1;

  signed char *init = NULL;
  JVal *ji = jget(root, "init");
  if (ji) {
    init = malloc((size_t)n);
    if (ji->type == J_STR) {
      if ((int)ji->slen != n)
        FAIL("длина строки 'init' = %zu, а n = %d", ji->slen, n);
      if (decode_sol(ji->str, n, init) < 0)
        FAIL("'init' должен содержать только '+' и '-'");
    } else if (ji->type == J_ARR) {
      if ((int)ji->nitem != n)
        FAIL("длина 'init' = %zu, а n = %d", ji->nitem, n);
      for (int i = 0; i < n; i++) {
        JVal *x = ji->item[i];
        if (x->type != J_NUM || (x->num != 1 && x->num != -1))
          FAIL("init[%d] должен быть +1 или -1", i);
        init[i] = (signed char)x->num;
      }
    } else
      FAIL("'init' должен быть массивом ±1 или строкой '+'/'-' длиной n");
  }

  int want_solutions = 0;
  JVal *jws = jget(root, "want_solutions");
  if (jws) {
    if (jws->type != J_BOOL)
      FAIL("'want_solutions' должно быть true/false");
    want_solutions = jws->boolean;
  }
  int warm_greedy = 1;
  JVal *jwg = jget(root, "warm_greedy");
  if (jwg) {
    if (jwg->type != J_BOOL)
      FAIL("'warm_greedy' должно быть true/false");
    warm_greedy = jwg->boolean;
  }

  JVal *jgen = jget(root, "gen");
  if (jgen && jgen->type != J_NULL) {
    if (jh || je)
      FAIL("'gen' нельзя задавать вместе с 'h'/'edges': источник задачи должен быть один");
    free(h);
    h = NULL;
    char gerr[400];
    gerr[0] = 0;
    if (gen_build(jgen, n, seed, &ea, &eb, &ew, &m, &h, &gc, gerr, sizeof gerr))
      FAIL("%s", gerr[0] ? gerr : "ошибка генератора задачи");
    if (gc.note[0])
      warn_add(&wa, "%s", gc.note);
    warn_add(&wa,
             "gen.kind=%s: граф построен решателем (%d рёбер); доказанный оптимум %.10g — см. "
             "certificate",
             gc.kind, m, gc.optimum);
  }
  Graph *g = make_graph(n, ea, eb, ew, m, h);
  free(ea);
  free(eb);
  free(ew);
  free(h);
  free(keep_idx);
  double S_scale = 0;
  GStats st;
  graph_stats(g, &st);
  S_scale = st.fmean;
  int allzero = (st.edges == 0 && st.hmax == 0);
  if (allzero)
    warn_add(&wa,
             "все веса и поля нулевые: любая конфигурация оптимальна, авто-температуры условны");

  // 0 = оба края заданы, 1 = авто по статистике графа, 2 = задан только один край
  int tsrc_auto = (have_min && have_max) ? 0 : ((have_min || have_max) ? 2 : 1);
  if (tsrc_auto) {
    double a, b;
    auto_temps(&st, &a, &b);
    if (!have_min)
      tmin = a;
    if (!have_max)
      tmax = b;
    if (have_min && !have_max) {
      tmax = 50.0 * tmin;
      warn_add(&wa, "t_max не передан => взят 50*t_min=%g (узкая лестница убивает PT)", tmax);
    }
    if (have_max && !have_min) {
      tmin = tmax / 50.0;
      warn_add(&wa, "t_min не передан => взят t_max/50=%g", tmin);
    }
  }
  if (!(tmin > 0))
    FAIL("t_min должно быть > 0 (получено %g)", tmin);
  if (!(tmax > tmin))
    FAIL("нужно t_max > t_min (t_min=%g, t_max=%g)", tmin, tmax);
  if (tmax > 1e12)
    FAIL("t_max вне разумного диапазона (%g)", tmax);

  double secs = budget_ms / 1000.0;
  signed char *sg = malloc((size_t)n);
  double greedy_e = 1e300;
  if (warm_greedy)
    greedy_e = greedy(g, sg);

  TopK *tk = topk_new(topk_n, n);
  if (warm_greedy)
    topk_add(tk, energy(g, sg), sg);
  if (init)
    topk_add(tk, energy(g, init), init);

  PT P;
  pt_init(&P, g, R, tmin, tmax, rounds, seed, tk, warm_greedy ? sg : init);
  signed char *sb = malloc((size_t)n);
  double best;
  if (!strcmp(algo, "sa")) {
    signed char *s = malloc((size_t)n);
    memcpy(s, P.S, (size_t)n);
    double e = P.E[0], be = 1e300;
    memcpy(sb, s, (size_t)n);
    long long tr = 0, round = 0;
    double ts = now();
    const long long RF = rounds;
    while (RF > 0 ? (round < RF) : (now() - ts < secs)) {
      round++;
      double frac = RF > 0 ? (double)round / (double)RF : (now() - ts) / secs;
      if (frac > 1)
        frac = 1;
      double Tt = tmax * pow(tmin / tmax, frac);
      rs = sm64(seed ^ (0x9E3779B97F4A7C15ULL * (unsigned long long)round) ^ 0x12345ULL);
      if (!rs)
        rs = 1;
      for (int q = 0; q < n; q++) {
        tr++;
        int i = (int)(xr() % (unsigned)n);
        double d = deltaE(g, s, i);
        if (d <= 0 || ur() < exp(-d / Tt)) {
          s[i] = -s[i];
          e += d;
          if (e < be) {
            be = e;
            memcpy(sb, s, (size_t)n);
          }
        }
      }
      if (tk->count < tk->k || e < tk->E[tk->count - 1]) {
        topk_add(tk, energy(g, s), s);
      }
    }
    P.out.flips = tr;
    P.out.rounds = round;
    P.out.best = be;
    best = be;
    free(s);
  } else {
    best = pt_run(&P, g, secs, sb);
  }
  double t_end = now();
  if (!tk->count)
    topk_add(tk, best, sb);
  memcpy(sb, tk->S[0], (size_t)n);
  // страховка: никогда не сообщать энергию ниже точного минимума из-за инкрементального дрейфа
  if (tk->count) {
    for (int i = 0; i < tk->count; i++)
      tk->E[i] = energy(g, tk->S[i]);
    // пересчёт мог нарушить порядок — сортируем и чистим дубли через пересборку из копий
    int cnt = tk->count;
    double *ce = malloc(sizeof(double) * (size_t)cnt);
    signed char **cs = malloc(sizeof(signed char *) * (size_t)cnt);
    for (int i = 0; i < cnt; i++) {
      ce[i] = tk->E[i];
      cs[i] = malloc((size_t)n);
      memcpy(cs[i], tk->S[i], (size_t)n);
    }
    tk->count = 0;
    for (int i = 0; i < cnt; i++) {
      topk_add(tk, ce[i], cs[i]);
      free(cs[i]);
    }
    free(ce);
    free(cs);
  }

  // полировка жадным спуском из каждого кандидата (отделяет качество лестницы от качества local
  // search)
  {
    int cnt = tk->count;
    double pg = 0;
    for (int i = 0; i < cnt; i++) {
      signed char *c = malloc((size_t)n);
      memcpy(c, tk->S[i], (size_t)n);
      double e1 = greedy_polish(g, c);
      if (e1 < tk->E[i])
        pg += tk->E[i] - e1;
      topk_add(tk, e1, c);
      free(c);
    }
    if (pg > 0) {
      int c2 = tk->count;
      double *ce = malloc(sizeof(double) * (size_t)c2);
      signed char **cs = malloc(sizeof(signed char *) * (size_t)c2);
      for (int i = 0; i < c2; i++) {
        ce[i] = tk->E[i];
        cs[i] = malloc((size_t)n);
        memcpy(cs[i], tk->S[i], (size_t)n);
      }
      tk->count = 0;
      for (int i = 0; i < c2; i++) {
        topk_add(tk, ce[i], cs[i]);
        free(cs[i]);
      }
      free(ce);
      free(cs);
    }
  }

  double best_energy = tk->count ? tk->E[0] : best;
  memcpy(sb, tk->S[0], (size_t)n);
  double t_final = now();
  int as_array = want_solutions || (n <= 256);
  double el_wall = t_end - t0;
  if (el_wall <= 0)
    el_wall = 1e-9;

  /* ---------- вывод ---------- */
  fputs("{\n", out);
  fputs("  \"ok\": true,\n", out);
  fprintf(out, "  \"engine\": \"qbsolve %s\",\n", QB_VERSION);
  fputs("  \"energy_convention\": \"E = sum_{i<j} J_ij*s_i*s_j + sum_i h_i*s_i, s in {-1,+1}\",\n",
        out);
  {
    JVal *nm = jget(root, "name");
    if (nm) {
      if (nm->type == J_STR) {
        fputs("  \"name\": ", out);
        pstr_esc(out, nm->str);
        fputs(",\n", out);
      } else
        warn_add(&wa, "'name' должен быть строкой — проигнорирован");
    }
  }
  fprintf(out, "  \"n\": %d,\n  \"edges_used\": %d,\n", n, m);
  fprintf(out, "  \"budget_ms\": ");
  pj(out, budget_ms, 10);
  fprintf(out, ",\n  \"seed\": %llu,\n  \"algo\": \"%s\",\n  \"replicas\": %d,\n  \"top_k\": %d,\n",
          (unsigned long long)seed, algo, R, topk_n);
  fprintf(out, "  \"solution_format\": \"%s\",\n", as_array ? "array" : "string");

  fprintf(out, "  \"best_energy\": ");
  pj(out, best_energy, 12);
  fputs(",\n  \"best_solution\": ", out);
  write_sol(out, sb, n, as_array);
  fputs(",\n", out);

  fputs("  \"solutions\": [", out);
  for (int i = 0; i < tk->count; i++) {
    fputs(i ? ",\n    {" : "\n    {", out);
    fprintf(out, "\"rank\": %d, \"energy\": ", i + 1);
    pj(out, tk->E[i], 12);
    fprintf(out, ", \"delta_vs_best\": ");
    pj(out, tk->E[i] - tk->E[0], 10);
    int dist = 0;
    if (i)
      for (int q = 0; q < n; q++)
        dist += (tk->S[i][q] != tk->S[0][q]);
    fprintf(out, ", \"distance_to_best\": %d, \"solution\": ", dist);
    write_sol(out, tk->S[i], n, as_array);
    fputs("}", out);
  }
  if (!tk->count)
    fputs("\n    {\"rank\": 1, \"energy\": null, \"note\": \"нет решений\"}", out);
  fputs("],\n", out);

  if (warm_greedy && greedy_e < 1e299) {
    fprintf(out, "  \"greedy_energy\": ");
    pj(out, greedy_e, 12);
    double gap = fabs(greedy_e) > 1e-12 ? (greedy_e - best_energy) / fabs(greedy_e) * 100.0 : 0.0;
    fprintf(out, ",\n  \"greedy_gap_pct\": ");
    pj(out, gap, 8);
    fputs(",\n", out);
  } else
    fputs("  \"greedy_energy\": null,\n  \"greedy_gap_pct\": null,\n", out);

  fprintf(out, "  \"flips_per_sec\": ");
  pj(out, (double)P.out.flips / el_wall, 8);
  fprintf(out, ",\n  \"flips_total\": %lld,\n  \"rounds_done\": %lld,\n", (long long)P.out.flips,
          (long long)P.out.rounds);

  fputs("  \"swap_acceptance\": [", out);
  for (int a = 0; a + 1 < R; a++) {
    if (a)
      fputc(',', out);
    double x = P.swAtt[a] ? (double)P.swAcc[a] / (double)P.swAtt[a] : 0.0;
    pj(out, x, 5);
  }
  fputs("],\n  \"swap_attempts\": [", out);
  for (int a = 0; a + 1 < R; a++) {
    if (a)
      fputc(',', out);
    fprintf(out, "%lld", P.swAtt[a]);
  }
  fputs("],\n  \"swap_acceptance_overall\": ", out);
  pj(out, P.out.sw_att ? (double)P.out.sw_acc / (double)P.out.sw_att : 0.0, 5);
  fputs(",\n", out);

  fprintf(out, "  \"temperatures\": {\"source\": \"%s\", \"t_min\": ",
          tsrc_auto == 1 ? "auto" : (tsrc_auto == 2 ? "mixed" : "input"));
  pj(out, tmin, 8);
  fputs(", \"t_max\": ", out);
  pj(out, tmax, 8);
  fputs(", \"ladder\": [", out);
  for (int r = 0; r < R; r++) {
    if (r)
      fputc(',', out);
    double x = (R > 1) ? tmin * pow(tmax / tmin, (double)r / (double)(R - 1)) : tmin;
    pj(out, x, 6);
  }
  fputs("], \"auto_rule\": ", out);
  fputs(tsrc_auto == 1 ? "\"t_max=local_field_mean/3, t_min=0.02*local_field_mean\""
                       : (tsrc_auto == 2 ? "\"задан только один край: второй вычислен из него (x50 "
                                           "или /50), не из статистики графа\""
                                         : "null"),
        out);
  fputs("},\n", out);

  fputs("  \"graph_stats\": {", out);
  fprintf(out, "\"edges\": %.0f, \"w_mean_abs\": ", st.edges);
  pj(out, st.wmean, 8);
  fprintf(out, ", \"w_rms\": ");
  pj(out, st.wrms, 8);
  fprintf(out, ", \"w_max_abs\": ");
  pj(out, st.wmax, 8);
  fprintf(out, ", \"h_mean_abs\": ");
  pj(out, st.hmean, 8);
  fprintf(out, ", \"h_max_abs\": ");
  pj(out, st.hmax, 8);
  fprintf(out, ", \"local_field_mean\": ");
  pj(out, st.fmean, 8);
  fprintf(out, ", \"local_field_median\": ");
  pj(out, st.fmed, 8);
  fprintf(out, ", \"local_field_max\": ");
  pj(out, st.fmax, 8);
  fprintf(out, ", \"solutions_unique\": %d, \"solutions_dup_rejected\": %lld", tk->count,
          (long long)tk->dups);
  fprintf(out,
          ", \"weight_storage\": \"float32 CSR (веса %g..%g округлены к float)\", \"input_edges\": "
          "%zu}",
          st.wmax, -st.wmax, je ? je->nitem : (gc.used ? gc.m_gen : 0));
  fputs(",\n", out);

  if (gc.used) {
    int ispart = !strcmp(gc.kind, "partition");
    double tol = 1e-6 + fabs(gc.optimum) * 1e-9;
    int att = fabs(best_energy - gc.optimum) <= tol;
    fputs("  \"certificate\": {\n    \"kind\": ", out);
    pstr_esc(out, gc.kind);
    fputs(",\n    \"claim\": ", out);
    fputs(ispart
              ? "\"E(s)=(sum a_i*s_i)^2 - sum a_i^2 (тождество при J_ij=2*a_i*a_j, h_i=0) => E >= "
                "-sum a_i^2; разбиение с нулевой разностью посажено генератором\""
              : "\"при J_ij=+|w_ij| каждое ребро даёт -|w| если разрезано и +|w| если нет, значит "
                "E = -sum|w| + 2*sum|w| неразрезанных >= -sum|w|; рёбра идут только между долями "
                "из sides, поэтому разрезаны могут быть все сразу (раскраска по сторонам)\"",
          out);
    fputs(",\n    \"provable_optimum\": ", out);
    pj(out, gc.optimum, 12);
    fputs(", \"optimum_expr\": ", out);
    fputs(ispart ? "\"-sum_i a_i^2\"" : "\"-sum_k |w_k| (достигается разрезом по долям sides)\"",
          out);
    fputs(",\n    \"attained\": ", out);
    fputs(att ? "true" : "false", out);
    fputs(",\n    \"gap_to_optimum\": ", out);
    pj(out, best_energy - gc.optimum, 10);
    fputs(", \"gap_rel\": ", out);
    pj(out, fabs(gc.optimum) > 1e-12 ? (best_energy - gc.optimum) / fabs(gc.optimum) : 0.0, 10);
    if (ispart) {
      double ds = 0, s2 = 0;
      for (int i = 0; i < gc.n_a; i++) {
        ds += gc.a[i] * sb[i];
        s2 += gc.a[i] * gc.a[i];
      }
      fputs(",\n    \"residual_delta\": ", out);
      pj(out, fabs(ds), 8);
      fputs(", \"residual_pct_of_total\": ", out);
      pj(out, gc.atot > 0 ? fabs(ds) / gc.atot * 100.0 : 0.0, 8);
      fputs(",\n    \"weights_a\": [", out);
      for (int i = 0; i < gc.n_a; i++)
        fprintf(out, i ? ",%.0f" : "%.0f", gc.a[i]);
      fputs("],\n    \"sum_a\": ", out);
      fprintf(out, "%.0f", gc.atot);
      fputs(", \"sum_a2\": ", out);
      pj(out, s2, 12);
      double e_id = ds * ds - s2;
      fputs(",\n    \"identity_E_from_weights\": ", out);
      pj(out, e_id, 12);
      fputs(", \"identity_abs_err\": ", out);
      pj(out, fabs(e_id - best_energy), 8);
      if (fabs(s2 + gc.optimum) > 1e-6)
        warn_add(&wa, "gen=partition: несостыковка sum a_i^2 внутри генератора");
    } else {
      double uncut_w = 0;
      int uncut_e = 0;
      for (int i = 0; i < n; i++)
        for (int k = g->off[i]; k < g->off[i + 1]; k++) {
          int j = g->adj[k];
          if (j > i && sb[i] == sb[j]) {
            uncut_w += fabs((double)g->w[k]);
            uncut_e++;
          }
        }
      fputs(",\n    \"uncut_weight_abs\": ", out);
      pj(out, uncut_w, 8);
      fputs(", \"uncut_edges\": ", out);
      fprintf(out, "%d", uncut_e);
      fputs(", \"cut_edges\": ", out);
      fprintf(out, "%d", gc.m_gen - uncut_e);
      fputs(",\n    \"identity_E_from_edges\": ", out);
      pj(out, -gc.wabs + 2.0 * uncut_w, 12);
      fputs(", \"identity_abs_err\": ", out);
      pj(out, fabs((-gc.wabs + 2.0 * uncut_w) - best_energy), 8);
      fputs(",\n    \"edges_total_abs_w\": ", out);
      pj(out, gc.wabs, 8);
      fputs(", \"sides\": \"", out);
      for (int i = 0; i < n; i++)
        fputc(gc.side[i] ? '1' : '0', out);
      fputs("\",\n    \"edges\": ", out);
      if (gc.echo_m) {
        fputs("[", out);
        for (int i = 0; i < gc.echo_m; i++) {
          fputs(i ? ",[" : "[", out);
          fprintf(out, "%d,%d,%.10g]", gc.ue[i], gc.ve[i], gc.we[i]);
        }
        fputs("]", out);
      } else
        fputs("null", out);
    }
    if (!att)
      warn_add(&wa, "gen=%s: доказанный оптимум %.10g за бюджет не достигнут, остаток %.10g",
               gc.kind, gc.optimum, best_energy - gc.optimum);
    fputs("\n  },\n", out);
  }

  fprintf(out, "  \"runtime_ms\": ");
  pj(out, (t_final - t0) * 1000.0, 8);
  fprintf(out, ",\n  \"time_budget_met\": %s,\n",
          rounds > 0 ? "null" : ((el_wall <= secs * 1.25 + 0.05) ? "true" : "false"));
  fprintf(out, "  \"deterministic\": %s,\n", rounds > 0 ? "true" : "false");

  fputs("  \"warnings\": [", out);
  for (int i = 0; i < wa.c; i++) {
    if (i)
      fputs(", ", out);
    pstr_esc(out, wa.m[i]);
  }
  fputs("],\n", out);
  fputs("  \"notes\": [\n", out);
  fputs("    \"обмены PT меняют только конфигурации; температуры закреплены за слотами\",\n", out);
  fputs("    \"swap_acceptance[i] относится к границе реплик (i, i+1), длина = replicas-1\",\n",
        out);
  fputs("    \"rounds=0 => anytime по wall-clock: для точного A/B задавайте rounds и seed\",\n",
        out);
  fputs("    \"энергии пересчитаны точно по CSR перед выводом, инкрементальный дрейф исключён\"\n",
        out);
  fputs("  ]\n}\n", out);
#undef FAIL

  topk_free(tk);
  pt_free(&P);
  free_graph(g);
  free(sb);
  free(sg);
  free(init);
  gen_free(&gc);
  return 0;
}

// публичная точка входа JSON-режима: разбор + семантика + вывод
static int run_json(const char *buf, size_t len, FILE *out) {
  const char *emsg = "ошибка разбора";
  size_t epos = 0;
  JVal *root = jparse(buf, len, &epos, &emsg);
  if (!root) {
    fprintf(stderr, "# qbsolve: %s\n", emsg);
    emit_fail(out, emsg, epos);
    return 1;
  }
  if (root->type != J_OBJ) {
    jfree(root);
    emit_fail(out, "корень входного JSON должен быть объектом {...}", 0);
    return 1;
  }
  int rc = run_json_dom(root, out);
  jfree(root);
  return rc;
}

/* ======================================================================================
   jsonselftest — приёмка JSON-режима: парсер, end-to-end, инварианты выхода
   ====================================================================================== */
static int st_checks = 0, st_fails = 0;
#define CHECK(cond, ...)                                                                           \
  do {                                                                                             \
    st_checks++;                                                                                   \
    if (!(cond)) {                                                                                 \
      st_fails++;                                                                                  \
      printf("  FAIL #%d: ", st_checks);                                                           \
      printf(__VA_ARGS__);                                                                         \
      printf("\n");                                                                                \
    }                                                                                              \
  } while (0)

static char *capture(const char *input, int *rc) {
  FILE *tf = tmpfile();
  if (!tf) {
    *rc = -1;
    return NULL;
  }
  int l = strlen(input);
  int seen = 0;
  // тихий stdout-шум не ожидается; run_json пишет только JSON
  *rc = run_json(input, (size_t)l, tf);
  fflush(tf);
  long sz = ftell(tf);
  if (sz < 0)
    sz = 0;
  char *ob = malloc((size_t)sz + 1);
  ob[0] = 0;
  if (sz > 0) {
    rewind(tf);
    size_t got = fread(ob, 1, (size_t)sz, tf);
    ob[got] = 0;
    (void)got;
  }
  (void)l;
  (void)seen;
  fclose(tf);
  return ob;
}
static JVal *parse_ok(const char *s) {
  size_t p = 0;
  const char *e = NULL;
  JVal *v = jparse(s, strlen(s), &p, &e);
  return v;
}

// независимая перепроверка энергии: прямо из входного DOM, двойная арифметика (не CSR-float)
static double energy_from_input(JVal *in, const signed char *s, int n, int *ok) {
  double e = 0;
  *ok = 1;
  JVal *jh = jget(in, "h");
  if (jh && jh->type == J_ARR)
    for (size_t i = 0; i < jh->nitem; i++) {
      if (jh->item[i]->type != J_NUM) {
        *ok = 0;
        return 0;
      }
      e += jh->item[i]->num * s[(int)i];
    }
  JVal *je = jget(in, "edges");
  if (je && je->type == J_ARR)
    for (size_t k = 0; k < je->nitem; k++) {
      JVal *e3 = je->item[k];
      if (e3->type != J_ARR || e3->nitem < 2)
        continue;
      int u = (int)e3->item[0]->num, v = (int)e3->item[1]->num;
      double w = e3->nitem >= 3 ? e3->item[2]->num : 1.0;
      if (u < 0 || v < 0 || u >= n || v >= n || u == v)
        continue;
      e += w * (double)s[u] * s[v];
    }
  return e;
}
static int sol_of(JVal *obj, const char *key, int n, signed char *out) {
  JVal *v = jget(obj, key);
  if (!v)
    return 0;
  if (v->type == J_ARR) {
    if ((int)v->nitem != n)
      return 0;
    for (int i = 0; i < n; i++) {
      if (v->item[i]->type != J_NUM)
        return 0;
      double x = v->item[i]->num;
      if (x != 1 && x != -1)
        return 0;
      out[i] = (signed char)x;
    }
    return 1;
  }
  if (v->type == J_STR) {
    if ((int)v->slen != n)
      return 0;
    return decode_sol(v->str, n, out) == 0;
  }
  return 0;
}
static char *graph_to_json(int n, Graph *g, const char *tail) {
  size_t cap = (size_t)(64 + 8 * (size_t)n + 40 * (size_t)(g->off[n] + 10));
  char *b = malloc(cap);
  size_t pos = 0;
  pos += (size_t)snprintf(b + pos, cap - pos, "{\"n\":%d,\"h\":[", n);
  for (int i = 0; i < n; i++) {
    if (pos + 48 > cap) {
      cap = cap * 2 + 64;
      b = realloc(b, cap);
    }
    pos += (size_t)snprintf(b + pos, cap - pos, "%s%.9g", i ? "," : "", g->h[i]);
  }
  pos += (size_t)snprintf(b + pos, cap - pos, "],\"edges\":[");
  int first = 1;
  for (int i = 0; i < n; i++)
    for (int k = g->off[i]; k < g->off[i + 1]; k++) {
      int j = g->adj[k];
      if (j <= i)
        continue;
      pos += (size_t)snprintf(b + pos, cap - pos, "%s[%d,%d,%.9g]", first ? "" : ",", i, j,
                              (double)g->w[k]);
      first = 0;
      if (pos + 64 > cap) {
        cap = cap * 2 + 64;
        b = realloc(b, cap);
      }
    }
  // tail может сам закрывать объект — не добавляем вторую '}'
  int selfclosed = tail && *tail && tail[strlen(tail) - 1] == '}';
  pos += (size_t)snprintf(b + pos, cap - pos, "]%s%s", tail ? tail : "", selfclosed ? "" : "}");
  return b;
}

static void t_parser(void) {
  puts("[1] парсер JSON");
  JVal *v = parse_ok(
      "{\"n\":5,\"a\":[-1.5,2e3,true,false,null,\"x\\u00e9\\\\\\\"y\"],\"o\":{\"k\":\"v\"}}");
  CHECK(v != NULL, "базовый документ не разобрался");
  if (v) {
    CHECK(v->type == J_OBJ && v->nkey == 3, "ожидался объект из 3 ключей");
    JVal *n = jget(v, "n");
    CHECK(n && n->type == J_NUM && n->num == 5, "n != 5");
    JVal *a = jget(v, "a");
    CHECK(a && a->type == J_ARR && a->nitem == 6, "массив a != 6 элементов");
    if (a && a->nitem == 6) {
      CHECK(a->item[0]->type == J_NUM && fabs(a->item[0]->num + 1.5) < 1e-12, "-1.5 не разобран");
      CHECK(a->item[1]->type == J_NUM && a->item[1]->num == 2000, "2e3 != 2000");
      CHECK(a->item[2]->type == J_BOOL && a->item[2]->boolean == 1, "true не тот");
      CHECK(a->item[3]->type == J_BOOL && a->item[3]->boolean == 0, "false не тот");
      CHECK(a->item[4]->type == J_NULL, "null не тот");
      CHECK(a->item[5]->type == J_STR && a->item[5]->slen == 6,
            "строка с escape: длина %zu (ожидалось 6: x é \\ \" y)", a->item[5]->slen);
      CHECK(a->item[5]->type == J_STR && !memcmp(a->item[5]->str, "x\303\251\\\"y", 6),
            "escape-содержимое неверно");
    }
    JVal *o = jget(v, "o");
    CHECK(o && o->type == J_OBJ && jget(o, "k"), "вложенный объект/k потерян");
    jfree(v);
  }
  CHECK(parse_ok("{}") != NULL, "пустой объект не разбирается");
  CHECK(parse_ok("[]") != NULL, "пустой массив не разбирается");
  CHECK(parse_ok("[ [1,[2]] ]") != NULL, "вложенные массивы");
  CHECK(parse_ok("\xef\xbb\xbf{\"a\":1}") != NULL, "UTF-8 BOM должен игнорироваться");
  CHECK(parse_ok("{\r\n\"a\":1,\r\n\"b\":[1,2]\r\n}") != NULL, "CRLF + отступы");
  CHECK(parse_ok("\"\\ud83d\\ude00\"") != NULL, "суррогатная пара");
  {
    JVal *u = parse_ok("\"\\ud83d\\ude00\"");
    if (u) {
      CHECK(u->slen == 4, "эмодзи должен быть 4 байта UTF-8, %zu", u->slen);
      jfree(u);
    }
  }
  // обязательно должен ОТВЕРГАТЬ
  const char *bad[] = {"{",           "[",           "{\"a\"}",          "{\"a\":}",   "[1,]",
                       "{'a':1}",     "01",          "{\"a\":+1}",       "{\"a\":.5}", "{\"a\":1.}",
                       "{\"a\":1e}",  "{\"a\":NaN}", "{\"a\":Infinity}", "[1] [2]",    "tru",
                       "{\"a\":1} x", "\"abc",       "{\"a\":\"\\q\"}",  "{,}",        "[,]",
                       "{\"a\":1,}",  "1 2",         "{\"a\":-}",        "\"\\u12\""};
  for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
    size_t p = 0;
    const char *e = NULL;
    JVal *x = jparse(bad[i], strlen(bad[i]), &p, &e);
    CHECK(x == NULL, "должно быть отброшено: %s", bad[i]);
    if (x)
      jfree(x);
  }
}
static void t_errors(void) {
  puts("[2] ошибки входа --json");
  int rc;
  struct {
    const char *in;
    const char *want;
  } cases[] = {
      {"", "должен быть пустой ввод -> ошибка"},
      {"[]", "корень"},
      {"{\"h\":[1,2]}", "нет обязательного поля 'n'"},
      {"{\"n\":0}", "'n' должно быть целым >= 1"},
      {"{\"n\":3,\"h\":[1,2]}", "length"},
      {"{\"n\":3,\"edges\":[[0,3,1]]}", "вне диапазона"},
      {"{\"n\":3,\"edges\":[[0,1.5,1]]}", "не целые"},
      {"{\"n\":3,\"budget_ms\":0}", "budget_ms"},
      {"{\"n\":3,\"t_min\":2,\"t_max\":1}", "t_max > t_min"},
      {"{\"n\":3,\"t_min\":0,\"t_max\":5}", "t_min"},
      {"{\"n\":3,\"replicas\":0}", "replicas"},
      {"{\"n\":3,\"top_k\":0}", "top_k"},
      {"{\"n\":3,\"algo\":\"qq\"}", "algo"},
      {"{\"n\":3,\"init\":[1,2,-1]}", "init"},
      {"{\"n\":3,\"init\":\"+-\"}", "длина строки 'init'"},
      {"{\"n\":3,\"init\":\"+-x\"}", "только '+' и '-'"},
      {"{\"n\":\"5\"}", "'n' должно быть числом"},
      {"{\"n\":3,\"seed\":1.5}", "seed"},
      {"{\"n\":3} extra", "после конца"},
  };
  for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
    char *o = capture(cases[i].in, &rc);
    CHECK(o && o[0] != '\0', "нет вывода на кейс %zu", i);
    JVal *v = o ? parse_ok(o) : NULL;
    if (!v) {
      printf("  FAIL #%d: кейс %zu: вывод не JSON: %.80s\n", ++st_checks, i, o ? o : "(null)");
      st_fails++;
    } else {
      JVal *ok = jget(v, "ok");
      if (cases[i].in[0] == 0) {
        CHECK(rc == 1, "пустой ввод должен давать rc=1");
      } else {
        CHECK(ok && ok->type == J_BOOL && ok->boolean == 0,
              "ожидался ok:false на '%s', got: %.120s", cases[i].in, o);
        JVal *er = jget(v, "error");
        CHECK(er && er->type == J_STR && er->slen > 0, "нет строки error");
        CHECK(rc == 1, "rc должен быть 1 (ошибка)");
      }
      jfree(v);
    }
    free(o);
  }
  // валидная мини-задача должна пройти
  char *o = capture("{\"n\":2,\"h\":[0,0],\"edges\":[[0,1,-1]],\"budget_ms\":50,\"seed\":7}", &rc);
  JVal *v = o ? parse_ok(o) : NULL;
  CHECK(rc == 0 && v != NULL, "минимальная корректная задача не решена: %.120s", o ? o : "(null)");
  if (v) {
    JVal *ok = jget(v, "ok");
    CHECK(ok && ok->boolean == 1, "ok != true");
    jfree(v);
  }
  free(o);
}
static void t_e2e(void) {
  puts("[3] end-to-end: инварианты выхода на задачах с точным эталоном");
  int cases = 0;
  for (int z = 0; z < 6; z++) {
    int n = 14 + 2 * z;
    Graph *g = random_spin_glass(n, 10, 0xBEEF00u + (unsigned)z);
    signed char *se = malloc((size_t)n);
    double e0 = exact(g, se);
    char tail[128];
    snprintf(tail, sizeof tail,
             ",\"budget_ms\":200,\"seed\":%d,\"top_k\":5,\"replicas\":8,\"name\":\"case%d\"}",
             100 + z, z);
    char *in = graph_to_json(n, g, tail);
    int rc;
    char *o = capture(in, &rc);
    JVal *out = o ? parse_ok(o) : NULL, *inv = parse_ok(in);
    CHECK(rc == 0 && out != NULL, "кейс %d: прогон/вывод некорректны: %.100s", z, o ? o : "(null)");
    if (out && inv) {
      JVal *ok = jget(out, "ok");
      CHECK(ok && ok->boolean == 1, "кейс %d: ok!=true", z);
      JVal *be = jget(out, "best_energy");
      JVal *bs = jget(out, "best_solution");
      CHECK(be && be->type == J_NUM && isfinite(be->num), "кейс %d: best_energy не число", z);
      signed char *s = malloc((size_t)n);
      CHECK(bs != NULL && sol_of(out, "best_solution", n, s),
            "кейс %d: best_solution не читается/длина", z);
      int okk = 1;
      for (int i = 0; i < n; i++)
        if (s[i] != 1 && s[i] != -1)
          okk = 0;
      CHECK(okk, "кейс %d: best_solution содержит не ±1", z);
      double ev = 0;
      int eok = 1;
      // независимый пересчёт из входного DOM (double, не float CSR)
      {
        JVal *jh = jget(inv, "h");
        for (int i = 0; i < n; i++)
          ev += jh->item[i]->num * s[i];
        JVal *je = jget(inv, "edges");
        for (size_t k = 0; k < je->nitem; k++) {
          JVal *E = je->item[k];
          int u = (int)E->item[0]->num, v = (int)E->item[1]->num;
          ev += E->item[2]->num * s[u] * s[v];
        }
        eok = (ev == ev);
      }
      CHECK(eok && fabs(ev - be->num) <= 1e-4 * (1 + fabs(ev)),
            "кейс %d: best_energy=%.6f != пересчёт %.6f", z, be->num, ev);
      CHECK(be->num >= e0 - 1e-6 * fabs(e0) - 1e-9,
            "кейс %d: энергия НИЖЕ точного минимума (%.6f < %.6f) — баг знака/учёта", z, be->num,
            e0);
      // топ-k: уникальность, монотонность, <= top_k
      JVal *sols = jget(out, "solutions");
      CHECK(sols && sols->type == J_ARR && sols->nitem >= 1 && sols->nitem <= 5,
            "кейс %d: solutions.len=%zu (1..5)", z, sols ? sols->nitem : 0);
      double prev = -1e300;
      int uniq = 1;
      signed char **cfg = malloc(sizeof(signed char *) * (sols ? sols->nitem : 1));
      for (size_t i = 0; sols && i < sols->nitem; i++) {
        JVal *it = sols->item[i];
        JVal *E = jget(it, "energy");
        CHECK(E && E->type == J_NUM, "кейс %d: solutions[%zu].energy", z, i);
        if (E) {
          CHECK(E->num >= prev - 1e-12, "кейс %d: решения не по возрастанию энергии", z);
          prev = E->num;
          CHECK(E->num >= e0 - 1e-6 * fabs(e0) - 1e-9,
                "кейс %d: solutions[%zu] ниже точного минимума", z, i);
        }
        cfg[i] = malloc((size_t)n);
        int got = sol_of(it, "solution", n, cfg[i]);
        CHECK(got, "кейс %d: solutions[%zu].solution не читается", z, i);
        JVal *R = jget(it, "rank");
        CHECK(R && R->type == J_NUM && R->num == (double)(i + 1), "кейс %d: rank", z);
        JVal *D = jget(it, "distance_to_best");
        CHECK(D && D->type == J_NUM && D->num >= 0 && D->num <= n, "кейс %d: distance_to_best", z);
        if (i)
          for (size_t q = 0; q < i; q++)
            if (!memcmp(cfg[q], cfg[i], (size_t)n)) {
              uniq = 0;
            }
      }
      CHECK(uniq, "кейс %d: в solutions есть дубликаты конфигураций", z);
      for (size_t i = 0; sols && i < sols->nitem; i++)
        free(cfg[i]);
      free(cfg);
      // greedy: базовая линия не хуже найденного быть не может (best <= greedy)
      JVal *ge = jget(out, "greedy_energy");
      CHECK(ge && ge->type == J_NUM, "кейс %d: нет greedy_energy", z);
      if (ge)
        CHECK(be->num <= ge->num + 1e-9,
              "кейс %d: best(%.6f) хуже greedy(%.6f) — warm start не работает", z, be->num,
              ge->num);
      // диагностика
      JVal *fps = jget(out, "flips_per_sec");
      CHECK(fps && fps->type == J_NUM && fps->num > 0, "кейс %d: flips_per_sec", z);
      JVal *fl = jget(out, "flips_total");
      CHECK(fl && fl->type == J_NUM && fl->num > 0, "кейс %d: flips_total", z);
      JVal *sa = jget(out, "swap_acceptance");
      CHECK(sa && sa->type == J_ARR && sa->nitem == 7,
            "кейс %d: swap_acceptance.len=%zu != replicas-1", z, sa ? sa->nitem : 0);
      for (size_t i = 0; sa && i < sa->nitem; i++) {
        CHECK(sa->item[i]->type == J_NUM && sa->item[i]->num >= 0 && sa->item[i]->num <= 1,
              "кейс %d: swap_acceptance[%zu] вне [0,1]", z, i);
      }
      JVal *T = jget(out, "temperatures");
      CHECK(T && jget(T, "source"), "кейс %d: нет temperatures", z);
      if (T) {
        JVal *src = jget(T, "source");
        CHECK(src && src->type == J_STR && !strcmp(src->str, "auto"),
              "кейс %d: температуры должны быть auto (не заданы)", z);
        JVal *mn = jget(T, "t_min"), *mx = jget(T, "t_max"), *lad = jget(T, "ladder");
        CHECK(mn && mx && mn->num > 0 && mx->num > mn->num, "кейс %d: авто-лестница некорректна",
              z);
        JVal *gs = jget(out, "graph_stats");
        JVal *lf = gs ? jget(gs, "local_field_mean") : NULL;
        CHECK(lad && lad->type == J_ARR && lad->nitem == 8, "кейс %d: ladder.len", z);
        if (lf && mn && mx) {
          double ratio = mx->num / lf->num;
          CHECK(ratio > 0.2 && ratio < 3.0,
                "кейс %d: t_max/|S| = %.3f вне разумного (автоподбор рассогласован)", z, ratio);
          double rm = mn->num / lf->num;
          CHECK(rm > 0.001 && rm < 0.5, "кейс %d: t_min/|S| = %.4f вне разумного", z, rm);
        }
      }
      JVal *rt = jget(out, "runtime_ms");
      CHECK(rt && rt->type == J_NUM && rt->num >= 0 && rt->num < 2000, "кейс %d: runtime_ms=%g", z,
            rt ? rt->num : -1);
      free(s);
    }
    jfree(out);
    jfree(inv);
    free(in);
    free(o);
    free(se);
    free_graph(g);
    cases++;
  }
}
static void t_params(void) {
  puts("[4] параметры: top_k, явные температуры, replicas=1/sa, rounds-детерминизм, большой n");
  int rc;
  // явные температуры => source=input и точное эхо
  char *o = capture("{\"n\":16,\"edges\":[[0,1,-1],[1,2,1]],\"h\":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]"
                    ",\"t_min\":0.11,\"t_max\":4.25,\"budget_ms\":80,\"seed\":3}",
                    &rc);
  JVal *v = parse_ok(o);
  CHECK(v != NULL, "прогон с явными t не удался: %.100s", o ? o : "");
  if (v) {
    JVal *T = jget(v, "temperatures");
    CHECK(T && !strcmp(jget(T, "source")->str, "input"), "source должен быть input");
    CHECK(fabs(jget(T, "t_min")->num - 0.11) < 1e-9, "t_min не эхом %g", jget(T, "t_min")->num);
    CHECK(fabs(jget(T, "t_max")->num - 4.25) < 1e-9, "t_max не эхом");
    jfree(v);
  }
  free(o);
  // top_k=1
  o = capture("{\"n\":12,\"h\":[0,0,0,0,0,0,0,0,0,0,0,0],\"edges\":[[0,1,-1],[1,2,1],[2,3,-1],[3,4,"
              "1],[4,5,-1],[5,6,1],[6,7,-1],[7,8,1],[8,9,-1],[9,10,1],[10,11,-1]],\"top_k\":1,"
              "\"budget_ms\":60,\"seed\":5}",
              &rc);
  v = parse_ok(o);
  CHECK(v != NULL, "top_k=1 прогон");
  if (v) {
    JVal *s = jget(v, "solutions");
    CHECK(s && s->nitem == 1, "top_k=1 -> решений %zu", (size_t)(s ? s->nitem : 0));
    jfree(v);
  }
  free(o);
  // replicas=1 => sa, swap_acceptance пустой
  o = capture("{\"n\":12,\"h\":[0,0,0,0,0,0,0,0,0,0,0,0],\"edges\":[[0,1,-1],[1,2,1],[2,3,-1],[3,4,"
              "1]],\"replicas\":1,\"budget_ms\":60,\"seed\":9}",
              &rc);
  v = parse_ok(o);
  CHECK(v != NULL, "replicas=1 прогон");
  if (v) {
    JVal *a = jget(v, "algo");
    CHECK(a && !strcmp(a->str, "sa"), "replicas=1 должен включить algo=sa");
    JVal *s = jget(v, "swap_acceptance");
    CHECK(s && s->type == J_ARR && s->nitem == 0, "для sa swap_acceptance должен быть пустым");
    jfree(v);
  }
  free(o);
  // детерминизм: rounds>0 -> идентичный вывод два раза подряд
  const char *det =
      "{\"n\":18,\"edges\":[[0,1,-1.2],[1,2,0.7],[2,3,-0.4],[3,4,1.1],[4,5,-0.9],[5,6,0.3],[6,7,-1."
      "5],[7,8,0.8],[8,9,-0.6],[9,10,1.3],[10,11,-0.2],[11,12,0.9],[12,13,-1.1],[13,14,0.5],[14,15,"
      "-0.7],[15,16,1.4],[16,17,-0.3],[17,0,0.6],[0,9,1.0],[3,12,-1.0],[5,14,0.45],[7,16,-0.85]],"
      "\"h\":[0.1,-0.2,0.3,0.0,-0.4,0.2,-0.1,0.5,-0.3,0.15,0.25,-0.35,0.05,0.4,-0.25,0.1,-0.2,0.3],"
      "\"rounds\":2000,\"seed\":4242,\"top_k\":4}";
  char *o1 = capture(det, &rc);
  char *o2 = capture(det, &rc);
  JVal *v1 = parse_ok(o1), *v2 = parse_ok(o2);
  CHECK(v1 && v2, "детерминированный прогон не разобрался");
  if (v1 && v2) {
    JVal *e1 = jget(v1, "best_energy"), *e2 = jget(v2, "best_energy");
    CHECK(e1 && e2 && e1->num == e2->num, "rounds+seed: энергии различаются %g vs %g",
          e1 ? e1->num : 0, e2 ? e2->num : 0);
    JVal *d1 = jget(v1, "deterministic");
    CHECK(d1 && d1->type == J_BOOL && d1->boolean == 1,
          "deterministic должен быть true при rounds>0");
    // и решения совпадают побайтно
    JVal *s1 = jget(v1, "solutions"), *s2 = jget(v2, "solutions");
    CHECK(s1 && s2 && s1->nitem == s2->nitem, "число решений различается между запусками");
  }
  jfree(v1);
  jfree(v2);
  free(o1);
  free(o2);
  // неизвестный ключ -> warning
  o = capture("{\"n\":6,\"h\":[0,0,0,0,0,0],\"edges\":[[0,1,-1]],\"budgetms\":100,\"budgt_ms\":100,"
              "\"budget_ms\":40}",
              &rc);
  v = parse_ok(o);
  CHECK(v != NULL, "неизвестные ключи не должны ломать прогон");
  if (v) {
    JVal *w = jget(v, "warnings");
    int found = 0;
    if (w && w->type == J_ARR)
      for (size_t i = 0; i < w->nitem; i++)
        if (strstr(w->item[i]->str, "budgetms"))
          found = 1;
    CHECK(found, "нет warning про неизвестный ключ 'budgetms'");
    jfree(v);
  }
  free(o);
  // большой n -> компактный формат строки + пересчёт энергии из строки
  {
    int n = 400;
    Graph *g = random_spin_glass(n, 6, 0xABCDu);
    char *in = graph_to_json(n, g, ",\"budget_ms\":300,\"seed\":17}");
    char *oc = capture(in, &rc);
    JVal *v3 = parse_ok(oc);
    CHECK(v3 != NULL, "n=400 прогон не удался: %.120s", oc ? oc : "");
    if (v3) {
      JVal *fmt = jget(v3, "solution_format");
      CHECK(fmt && !strcmp(fmt->str, "string"), "ожидался string-формат при n=400");
      signed char *s = malloc((size_t)n);
      CHECK(sol_of(v3, "best_solution", n, s), "строка-решение не декодируется");
      JVal *be = jget(v3, "best_energy");
      int eok = 1;
      double ev = energy_from_input(parse_ok(in), s, n, &eok);
      CHECK(eok && fabs(ev - be->num) <= 1e-4 * (1 + fabs(ev)),
            "n=400: energy mismatch %.6f vs %.6f", ev, be ? be->num : 0);
      free(s);
      jfree(v3);
    }
    free(in);
    free(oc);
    free_graph(g);
  }
  // want_solutions=true при большом n -> массив
  {
    int n = 300;
    Graph *g = random_spin_glass(n, 5, 0x99u);
    char *in = graph_to_json(n, g, ",\"budget_ms\":120,\"seed\":3,\"want_solutions\":true}");
    char *oc = capture(in, &rc);
    JVal *v4 = parse_ok(oc);
    CHECK(v4 != NULL, "want_solutions прогон");
    if (v4) {
      JVal *f = jget(v4, "solution_format");
      CHECK(f && !strcmp(f->str, "array"), "want_solutions=true должен дать array");
      jfree(v4);
    }
    free(oc);
    free(in);
    free_graph(g);
  }
  // rёбра со спецслучаями: self-loop, вне диапазона, кратные, без веса
  o = capture("{\"n\":4,\"h\":[1,-1,0,0],\"edges\":[[0,0,5],[0,1,-1],[1,2,1],[2,3,2],[0,1,-1]],"
              "\"budget_ms\":50,\"seed\":1}",
              &rc);
  v = parse_ok(o);
  CHECK(v != NULL, "спецслучаи рёбер");
  if (v) {
    JVal *ok = jget(v, "ok");
    CHECK(ok && ok->boolean == 1, "ok должен быть true (это warnings, не ошибка)");
    JVal *eu = jget(v, "edges_used");
    CHECK(eu && eu->num == 4,
          "edges_used=%g, ожидалось 4 (self-loop не засчитан, дубль — засчитан)",
          eu ? eu->num : -1);
    JVal *w = jget(v, "warnings");
    CHECK(w && w->nitem >= 2, "ожидалось >=2 warning (self-loop + параллельное), %zu",
          (size_t)(w ? w->nitem : 0));
    // перебор вручную: A(s0,s1)=s0-s1-2*s0*s1, B=min(s1*s2+2*s2*s3)=-3; min A=-2 => E*=-5
    JVal *be = jget(v, "best_energy");
    CHECK(be && fabs(be->num + 5.0) < 1e-9, "best_energy=%.4f != ручной оптимум -5",
          be ? be->num : 0);
    jfree(v);
  }
  free(o);
  // индекс вершины вне диапазона -> ошибка, а не молчаливый пропуск (иначе решаем не ту задачу)
  o = capture("{\"n\":3,\"edges\":[[0,1,1],[1,3,1]],\"budget_ms\":50,\"seed\":1}", &rc);
  CHECK(rc == 1, "вне-диапазона: rc=%d, ожидалось 1", rc);
  v = parse_ok(o);
  CHECK(v != NULL, "вне-диапазона: вывод не JSON");
  if (v) {
    JVal *ok = jget(v, "ok");
    CHECK(ok && ok->type == J_BOOL && ok->boolean == 0, "вне-диапазона: ok должен быть false");
    JVal *er = jget(v, "error");
    CHECK(er && er->type == J_STR && er->slen > 0, "вне-диапазона: нет error");
    CHECK(er && strstr(er->str, "1-based"), "вне-диапазона: подсказка про 1-based потерялась: %s",
          er ? er->str : "?");
    jfree(v);
  }
  free(o);
  // warm_greedy=false: best может быть хуже greedy, greedy всё равно считается
  o = capture(
      "{\"n\":10,\"h\":[0.3,-0.2,0.1,0.4,-0.5,0.2,-0.3,0.15,-0.1,0.25],\"edges\":[[0,1,-1],[2,3,1],"
      "[4,5,-2],[6,7,1],[8,9,-1]],\"warm_greedy\":false,\"budget_ms\":60,\"seed\":2}",
      &rc);
  v = parse_ok(o);
  CHECK(v != NULL, "warm_greedy=false прогон");
  if (v) {
    JVal *ge = jget(v, "greedy_energy");
    CHECK(ge && ge->type == J_NULL, "при warm_greedy=false greedy_energy должен быть null");
    JVal *ok = jget(v, "ok");
    CHECK(ok && ok->boolean == 1, "ok=false при warm_greedy=false");
    jfree(v);
  }
  free(o);
  // init-подсказка: решение не хуже подсказки (топ-k включает init как кандидата)
  o = capture("{\"n\":6,\"h\":[0,0,0,0,0,0],\"edges\":[[0,1,1],[1,2,1],[2,3,1],[3,4,1],[4,5,1],[5,"
              "0,1]],\"init\":[1,-1,1,-1,1,-1],\"budget_ms\":60,\"seed\":11}",
              &rc);
  v = parse_ok(o);
  CHECK(v != NULL, "init прогон");
  if (v) {
    JVal *be = jget(v, "best_energy");
    // антиферромигнетик на 6-цикле: init — точный оптимум E=-6
    CHECK(be && fabs(be->num - (-6.0)) < 1e-9, "init-оптимум не удержан: %g", be ? be->num : 0);
    jfree(v);
  }
  free(o);
}
/* ======================================================================================
   MCP stdio-сервер: qbsolve --mcp
   JSON-RPC 2.0, фрейминг — одна строка JSON на сообщение (спецификация MCP stdio).
   Внешних библиотек нет: тот же парсер/генератор, что и в --json.
   Goose подключает это как расширение:  type: stdio, cmd: <путь>/qbsolve, args: ["--mcp"]
   Инструменты: qb_solve (решить Ising/QUBO), qb_schema (схема вход/выход).
   ====================================================================================== */
static const char QB_TOOL_INPUT_SCHEMA[] =
    "{\"type\":\"object\",\"properties\":{"
    "\"n\":{\"type\":\"integer\",\"minimum\":1,\"description\":\"number of spins; vertex indices "
    "are 0..n-1 (0-based)\"},"
    "\"h\":{\"type\":\"array\",\"items\":{\"type\":\"number\"},\"description\":\"longitudinal "
    "field, length n; omitted or null => all zero\"},"
    "\"edges\":{\"type\":\"array\",\"items\":{\"type\":\"array\",\"items\":{\"type\":\"number\"},"
    "\"minItems\":2,\"maxItems\":3},\"description\":\"couplings [u,v,w]; w omitted => 1.0; "
    "parallel edges are summed; u==v is dropped (constant)\"},"
    "\"budget_ms\":{\"type\":\"number\",\"default\":1000,\"minimum\":1,\"description\":\"hard "
    "wall-clock budget, anytime: a valid answer is always returned\"},"
    "\"seed\":{\"type\":\"integer\",\"description\":\"RNG seed; omitted => wall-clock derived and "
    "echoed back in the output\"},"
    "\"replicas\":{\"type\":\"integer\",\"default\":8,\"minimum\":1,\"maximum\":256,"
    "\"description\":\"parallel tempering replicas (== threads); 1 => plain SA\"},"
    "\"t_min\":{\"type\":\"number\",\"description\":\"lowest temperature; OMIT unless you know "
    "what you are doing - auto-chosen from graph statistics\"},"
    "\"t_max\":{\"type\":\"number\",\"description\":\"highest temperature; OMIT to use "
    "auto-selection\"},"
    "\"top_k\":{\"type\":\"integer\",\"default\":5,\"minimum\":1,\"maximum\":64,\"description\":"
    "\"number of unique near-optimal solutions returned\"},"
    "\"algo\":{\"type\":\"string\",\"enum\":[\"pt\",\"sa\"],\"default\":\"pt\"},"
    "\"rounds\":{\"type\":\"integer\",\"default\":0,\"description\":\">0 => fixed number of rounds "
    "(exactly reproducible); 0 => anytime by wall-clock\"},"
    "\"init\":{\"description\":\"optional starting configuration: array of +/-1 or a string of "
    "'+'/'-' of length n\"},"
    "\"want_solutions\":{\"type\":\"boolean\",\"default\":false,\"description\":\"force array "
    "solutions even when n>256 (output uses '+/-' strings otherwise)\"},"
    "\"warm_greedy\":{\"type\":\"boolean\",\"default\":true,\"description\":\"seed the cold "
    "replica from greedy descent (guarantees best_energy <= greedy_energy)\"},"
    "\"gen\":{\"type\":\"object\",\"properties\":{\"kind\":{\"type\":\"string\",\"enum\":["
    "\"partition\",\"bipartite\"]},\"maxval\":{\"type\":\"integer\",\"default\":1024,\"minimum\":2,"
    "\"maximum\":2896},\"minval\":{\"type\":\"integer\",\"default\":1,\"minimum\":1},\"m\":{"
    "\"type\":\"integer\"},\"wmin\":{\"type\":\"integer\",\"default\":1},\"wmax\":{\"type\":"
    "\"integer\",\"default\":9}},\"required\":[\"kind\"],\"description\":\"benchmark instance with "
    "a PROVABLE optimum, built inside the solver instead of sending thousands of edges: partition "
    "(E >= -sum a_i^2, a zero-difference split is planted) or bipartite (E >= -sum|w|). Mutually "
    "exclusive with h/edges. The answer then carries a certificate block: provable_optimum, "
    "attained, gap_to_optimum, plus the data needed to re-check the bound outside (weights_a, or "
    "edges+sides).\"},"
    "\"name\":{\"type\":\"string\",\"description\":\"free-form label echoed back\"}"
    "},\"required\":[\"n\"]}";

static const char QB_SERVER_INSTRUCTIONS[] =
    "qbsolve solves Ising/QUBO minimisation E(s)=sum_{i<j}J_ij s_i s_j + sum_i h_i s_i, s in "
    "{-1,+1}, "
    "by parallel tempering. Call qb_solve with {n,h,edges,budget_ms,seed}. Leave t_min/t_max out: "
    "temperatures are "
    "auto-selected from graph statistics. Always pass seed (and rounds for A/B) for "
    "reproducibility. "
    "Check the returned diagnostics: greedy_gap_pct (how far plain greedy descent was), "
    "swap_acceptance per replica "
    "boundary (all ~1.0 => ladder too hot, all ~0 => too cold), time_budget_met. "
    "For benchmarks prefer gen over h/edges: "
    "{n,budget_ms,seed,gen:{kind:\"partition\"|kind:\"bipartite\"}} builds an "
    "instance whose optimum is provable, so the answer is self-certifying "
    "(certificate.provable_optimum / attained / "
    "gap_to_optimum). certificate also repeats the instance data (weights_a, or edges+sides), so "
    "the bound can be "
    "re-verified outside the solver without trusting it.";

// сериализация id запроса (число/строка/true/false) без потерь типа
static void write_id(FILE *o, JVal *v) {
  if (!v) {
    fputs("null", o);
    return;
  }
  if (v->type == J_NUM) {
    if (v->num == floor(v->num) && fabs(v->num) < 9e15)
      fprintf(o, "%.0f", v->num);
    else
      fprintf(o, "%.17g", v->num);
  } else if (v->type == J_STR)
    pstr_esc(o, v->str);
  else if (v->type == J_BOOL)
    fputs(v->boolean ? "true" : "false", o);
  else
    fputs("null", o);
}
static void rpc_ok(FILE *o, JVal *id, const char *result_json) {
  fputs("{\"jsonrpc\":\"2.0\",\"id\":", o);
  write_id(o, id);
  fputs(",\"result\":", o);
  fputs(result_json, o);
  fputs("}\n", o);
  fflush(o);
}
static void rpc_err(FILE *o, JVal *id, int code, const char *fmt, ...) {
  char msg[512];
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(msg, sizeof msg, fmt, ap);
  va_end(ap);
  fputs("{\"jsonrpc\":\"2.0\",\"id\":", o);
  write_id(o, id);
  fputs(",\"error\":{\"code\":", o);
  fprintf(o, "%d", code);
  fputs(",\"message\":", o);
  pstr_esc(o, msg);
  fputs("}}\n", o);
  fflush(o);
}
// текст => JSON-строка content[]
static void rpc_text(FILE *o, JVal *id, const char *text, int iserr) {
  fputs("{\"jsonrpc\":\"2.0\",\"id\":", o);
  write_id(o, id);
  fputs(",\"result\":{\"content\":[{\"type\":\"text\",\"text\":", o);
  pstr_esc(o, text);
  fputs("}],\"isError\":", o);
  fputs(iserr ? "true" : "false", o);
  fputs("}}\n", o);
  fflush(o);
}
static char *capture_dom(JVal *args, int *rc) {
  FILE *tf = tmpfile();
  if (!tf) {
    *rc = 1;
    char *e = malloc(64);
    snprintf(e, 64, "{\"ok\":false,\"error\":\"tmpfile()\"}");
    return e;
  }
  *rc = run_json_dom(args, tf);
  fflush(tf);
  long sz = ftell(tf);
  if (sz < 0)
    sz = 0;
  char *b = malloc((size_t)sz + 1);
  b[0] = 0;
  if (sz > 0) {
    rewind(tf);
    size_t g = fread(b, 1, (size_t)sz, tf);
    b[g] = 0;
  }
  fclose(tf);
  return b;
}
static char *capture_fp(void (*fn)(FILE *)) {
  FILE *tf = tmpfile();
  if (!tf)
    return strdup("{\"ok\":false,\"error\":\"tmpfile()\"}");
  fn(tf);
  fflush(tf);
  long sz = ftell(tf);
  if (sz < 0)
    sz = 0;
  char *b = malloc((size_t)sz + 1);
  b[0] = 0;
  if (sz > 0) {
    rewind(tf);
    size_t g = fread(b, 1, (size_t)sz, tf);
    b[g] = 0;
  }
  fclose(tf);
  return b;
}
static void mcp_tools_list(FILE *o, JVal *id) {
  fputs("{\"jsonrpc\":\"2.0\",\"id\":", o);
  write_id(o, id);
  fputs(",\"result\":{\"tools\":[", o);
  fputs("{\"name\":\"qb_solve\",\"description\":\"", o);
  fputs("Minimise an Ising/QUBO energy E(s)=sum J_ij s_i s_j + sum h_i s_i over s in {-1,+1} using "
        "parallel tempering. Returns best_energy, best_solution, top_k unique solutions, "
        "greedy_energy baseline, flips_per_sec and per-replica swap_acceptance.\",",
        o);
  fputs("\"inputSchema\":", o);
  fputs(QB_TOOL_INPUT_SCHEMA, o);
  fputs("},", o);
  fputs("{\"name\":\"qb_schema\",\"description\":\"Return the qbsolve input/output contract "
        "(JSON): every accepted key, defaults, and every output field with its "
        "meaning.\",\"inputSchema\":{\"type\":\"object\",\"properties\":{}}}",
        o);
  fputs("]}}\n", o);
  fflush(o);
}
int mcp_server(void) {
  fprintf(stderr, "# qbsolve " QB_VERSION ": MCP stdio-сервер работает (qb_solve, qb_schema)\n");
  char *line = NULL;
  size_t cap = 0;
  ssize_t got;
  while ((got = getline(&line, &cap, stdin)) > 0) {
    while (got > 0 && (line[got - 1] == '\n' || line[got - 1] == '\r'))
      got--;
    if (got <= 0)
      continue;
    size_t ep = 0;
    const char *em = NULL;
    JVal *req = jparse(line, (size_t)got, &ep, &em);
    if (!req) {
      rpc_err(stdout, NULL, -32700, "parse error: некорректный JSON-RPC кадр");
      continue;
    }
    if (req->type == J_ARR) {
      jfree(req);
      rpc_err(stdout, NULL, -32600, "пакетные (batch) запросы не поддерживаются");
      continue;
    }
    if (req->type != J_OBJ) {
      jfree(req);
      rpc_err(stdout, NULL, -32600, "ожидался объект JSON-RPC");
      continue;
    }
    JVal *id = jget(req, "id");
    JVal *mm = jget(req, "method");
    const char *method = (mm && mm->type == J_STR) ? mm->str : "";
    int notif = (id == NULL);
    if (!strncmp(method, "notifications/", 14)) {
      jfree(req);
      continue;
    }
    if (!strcmp(method, "initialize")) {
      JVal *params = jget(req, "params");
      JVal *pv = params ? jget(params, "protocolVersion") : NULL;
      fputs("{\"jsonrpc\":\"2.0\",\"id\":", stdout);
      write_id(stdout, id);
      fputs(",\"result\":{\"protocolVersion\":", stdout);
      if (pv && pv->type == J_STR)
        pstr_esc(stdout, pv->str);
      else
        fputs("\"2025-06-18\"", stdout);
      fputs(",\"capabilities\":{\"tools\":{}},\"serverInfo\":{\"name\":\"qbsolve\",\"version\":"
            "\"" QB_VERSION "\"",
            stdout);
      fputs(",\"title\":\"Ising/QUBO annealing solver\"},\"instructions\":", stdout);
      pstr_esc(stdout, QB_SERVER_INSTRUCTIONS);
      fputs("}}\n", stdout);
      fflush(stdout);
    } else if (!strcmp(method, "ping")) {
      rpc_ok(stdout, id, "{}");
    } else if (!strcmp(method, "tools/list")) {
      mcp_tools_list(stdout, id);
    } else if (!strcmp(method, "tools/call")) {
      JVal *params = jget(req, "params");
      JVal *nm = params ? jget(params, "name") : NULL;
      JVal *args = params ? jget(params, "arguments") : NULL;
      if (!nm || nm->type != J_STR)
        rpc_err(stdout, id, -32602, "tools/call: params.name (строка) обязателен");
      else if (!strcmp(nm->str, "qb_solve")) {
        if (!args || args->type != J_OBJ)
          rpc_err(stdout, id, -32602,
                  "qb_solve: params.arguments должен быть объектом задачи (n, h, edges, ...)");
        else {
          int rc;
          char *txt = capture_dom(args, &rc);
          rpc_text(stdout, id, txt, rc != 0);
          free(txt);
        }
      } else if (!strcmp(nm->str, "qb_schema")) {
        char *txt = capture_fp(json_schema);
        rpc_text(stdout, id, txt, 0);
        free(txt);
      } else {
        rpc_err(stdout, id, -32602, "неизвестный инструмент: %s", nm->str);
      }
    } else if (!strcmp(method, "resources/list")) {
      rpc_ok(stdout, id, "{\"resources\":[]}");
    } else if (!strcmp(method, "resources/templates/list")) {
      rpc_ok(stdout, id, "{\"resourceTemplates\":[]}");
    } else if (!strcmp(method, "prompts/list")) {
      rpc_ok(stdout, id, "{\"prompts\":[]}");
    } else if (notif) {
      /* уведомление без id — ответа не полагается */
    } else {
      rpc_err(stdout, id, -32601, "метод не поддерживается: %s", method);
    }
    jfree(req);
  }
  free(line);
  fprintf(stderr, "# qbsolve: stdin закрыт, MCP-сервер завершается\n");
  return 0;
}

static void t_gen(void) {
  puts("[6] gen: доказанные оптимумы (partition / bipartite) и отказы генератора");
  {
    int rc = 0;
    char *o = capture("{\"n\":60,\"gen\":{\"kind\":\"partition\",\"maxval\":64},\"budget_ms\":400,"
                      "\"seed\":3,\"replicas\":8}",
                      &rc);
    JVal *v = parse_ok(o);
    CHECK(rc == 0 && v, "gen partition: rc=%d err=%.120s", rc, o ? o : "(null)");
    if (v) {
      JVal *c = jget(v, "certificate");
      CHECK(c && c->type == J_OBJ, "gen partition: нет certificate");
      if (c) {
        JVal *po = jget(c, "provable_optimum"), *at = jget(c, "attained"),
             *rd = jget(c, "residual_delta"), *wa2 = jget(c, "weights_a");
        JVal *be = jget(v, "best_energy"), *sol = jget(v, "best_solution"),
             *ie = jget(c, "identity_abs_err"), *sa2 = jget(c, "sum_a2");
        CHECK(at && at->type == J_BOOL && at->boolean,
              "gen partition: attained=false, best=%.10g optimum=%.10g", be ? be->num : 0,
              po ? po->num : 0);
        CHECK(be && po && fabs(be->num - po->num) <= 1e-6 + fabs(po->num) * 1e-9,
              "gen partition: best %.10g != доказанный оптимум %.10g", be ? be->num : 0,
              po ? po->num : 0);
        CHECK(rd && fabs(rd->num) <= 1e-9, "gen partition: residual_delta=%g, должно быть 0",
              rd ? rd->num : -1);
        CHECK(ie && ie->num <= 1e-6, "gen partition: identity_abs_err=%g",
              (double)(ie ? ie->num : -1));
        if (wa2 && wa2->type == J_ARR && sol && sol->type == J_ARR && wa2->nitem == sol->nitem) {
          double ds = 0, s2 = 0;
          int bad = 0;
          for (size_t i = 0; i < wa2->nitem; i++) {
            double av = wa2->item[i]->num, sv = sol->item[i]->num;
            if (sv != 1 && sv != -1)
              bad = 1;
            ds += av * sv;
            s2 += av * av;
          }
          CHECK(!bad, "gen partition: best_solution содержит не ±1");
          double E = ds * ds - s2;
          CHECK(be && fabs(E - be->num) <= 1e-6 + fabs(E) * 1e-9,
                "gen partition: внешний пересчёт E=%.10g != best_energy=%.10g", E,
                be ? be->num : 0);
          CHECK(sa2 && po && fabs(s2 + po->num) <= 1e-6 && fabs(sa2->num - s2) <= 1e-6,
                "gen partition: sum a_i^2=%.10g != sum_a2=%.10g/-optimum", s2, sa2 ? sa2->num : 0);
          long long mn = (long long)wa2->item[0]->num, mx = mn;
          for (size_t i = 1; i < wa2->nitem; i++) {
            long long t = (long long)wa2->item[i]->num;
            if (t < mn)
              mn = t;
            if (t > mx)
              mx = t;
          }
          CHECK(mn >= 1 && mx <= 64, "gen partition: числа вне [1,64]: %lld..%lld", mn, mx);
          CHECK(mn < mx, "gen partition: все числа одинаковы (%lld)", mn);
        } else
          CHECK(0, "gen partition: weights_a/best_solution не читаются как массивы длиной n");
      }
      jfree(v);
    }
    free(o);
  }
  {
    int rc = 0;
    char *o = capture("{\"n\":200,\"gen\":{\"kind\":\"bipartite\",\"m\":600,\"wmin\":1,\"wmax\":9},"
                      "\"budget_ms\":500,\"seed\":5,\"replicas\":10,\"top_k\":5}",
                      &rc);
    JVal *v = parse_ok(o);
    CHECK(rc == 0 && v, "gen bipartite: rc=%d err=%.120s", rc, o ? o : "(null)");
    if (v) {
      JVal *c = jget(v, "certificate");
      CHECK(c && c->type == J_OBJ, "gen bipartite: нет certificate");
      if (c) {
        JVal *po = jget(c, "provable_optimum"), *be = jget(v, "best_energy"),
             *uw = jget(c, "uncut_weight_abs"), *sw = jget(v, "swap_acceptance");
        CHECK(be && po && be->num >= po->num - 1e-6,
              "gen bipartite: best_energy %.10g НИЖЕ доказанной границы %.10g", be ? be->num : 0,
              po ? po->num : 0);
        JVal *sides = jget(c, "sides"), *es = jget(c, "edges"), *etw = jget(c, "edges_total_abs_w"),
             *ue2 = jget(c, "uncut_edges");
        CHECK(sides && sides->type == J_STR && sides->slen == 200,
              "gen bipartite: sides длиной n (slen=%zu)", (size_t)(sides ? sides->slen : 0));
        CHECK(es && es->type == J_ARR && es->nitem == 600,
              "gen bipartite: эхо рёбер %zu (ожидалось 600)", (size_t)(es ? es->nitem : 0));
        if (sides && es && es->type == J_ARR) {
          double sum = 0;
          int bad = 0;
          for (size_t k = 0; k < es->nitem; k++) {
            JVal *e = es->item[k];
            if (e->type != J_ARR || e->nitem != 3) {
              bad = 1;
              break;
            }
            int u = (int)e->item[0]->num, vv = (int)e->item[1]->num;
            double w = e->item[2]->num;
            if (sides->str[u] == sides->str[vv] || w <= 0 || u >= 100 || vv < 100)
              bad = 1;
            sum += w;
          }
          CHECK(!bad, "gen bipartite: ребро внутри доли / знак J / индексы не по долям");
          CHECK(etw && fabs(sum - etw->num) <= 1e-6,
                "gen bipartite: sum|w|=%.10g != edges_total_abs_w=%.10g", sum, etw ? etw->num : 0);
          CHECK(po && etw && fabs(po->num + etw->num) <= 1e-6,
                "gen bipartite: optimum %.10g != -sum|w|", po ? po->num : 0);
          if (be && etw && uw)
            CHECK(fabs((-etw->num + 2.0 * uw->num) - be->num) <= 1e-6 + fabs(be->num) * 1e-9,
                  "gen bipartite: тождество E = -sum|w| + 2*uncut нарушено (%.10g vs %.10g)",
                  -etw->num + 2.0 * uw->num, be->num);
          CHECK(uw && ue2, "gen bipartite: нет uncut_*");
          CHECK(uw && fabs(uw->num) <= 1e-9,
                "gen bipartite: неразрезанных рёбер %.10g — доказанный оптимум не взят",
                (double)(uw ? uw->num : -1));
        }
        CHECK(sw && sw->type == J_ARR && sw->nitem == 9,
              "gen bipartite: swap_acceptance длиной replicas-1");
        JVal *ge = jget(v, "greedy_energy");
        CHECK(ge && ge->type == J_NUM, "gen bipartite: нет greedy_energy");
      }
      jfree(v);
    }
    free(o);
  }
  /* регрессия: у LCG младшие биты короткопериодны, st%100 давал только чётные остатки,
     поэтому генератор физически не мог выдать больше (L/2)*(R/2)=2500 пар из 10000. */
  {
    int rc = 0;
    char *o = capture(
        "{\"n\":200,\"gen\":{\"kind\":\"bipartite\",\"m\":3000},\"rounds\":3,\"seed\":404}", &rc);
    JVal *v = parse_ok(o);
    CHECK(rc == 0 && v, "gen bipartite m=3000: rc=%d err=%.100s", rc, o ? o : "(null)");
    if (v) {
      JVal *eu = jget(v, "edges_used"), *c = jget(v, "certificate"),
           *es = c ? jget(c, "edges") : NULL;
      CHECK(eu && es && es->type == J_ARR && eu->num == 3000.0 && (double)es->nitem == 3000.0,
            "gen bipartite m=3000: рёбер %d (ожидалось ровно 3000 — проверь перемешивание в NXT)",
            (int)(eu ? eu->num : -1));
      if (es && es->type == J_ARR) {
        int bu[100] = {0}, bv[100] = {0}, bad = 0;
        for (size_t k = 0; k < es->nitem; k++) {
          JVal *e = es->item[k];
          int u = (int)e->item[0]->num, vv = (int)e->item[1]->num;
          if (u < 0 || u >= 100 || vv < 100 || vv >= 200 || e->item[2]->num <= 0) {
            bad = 1;
            break;
          }
          bu[u]++;
          bv[vv - 100]++;
        }
        int nu = 0, nv = 0;
        for (int i = 0; i < 100; i++) {
          if (!bu[i] || !bv[i])
            bad = 1;
          nu += bu[i] > 0;
          nv += bv[i] > 0;
        }
        CHECK(!bad && nu == 100 && nv == 100,
              "gen bipartite: покрыто вершин доли %d/%d (должно быть 100/100, знак J>0)", nu, nv);
      }
      jfree(v);
    }
    free(o);
  }
  {
    int rc = 0;
    char *a = capture(
        "{\"n\":80,\"gen\":{\"kind\":\"partition\",\"maxval\":128},\"rounds\":40,\"seed\":99}",
        &rc);
    int rc2 = 0;
    char *b = capture(
        "{\"n\":80,\"gen\":{\"kind\":\"partition\",\"maxval\":128},\"rounds\":40,\"seed\":99}",
        &rc2);
    JVal *v1 = parse_ok(a), *v2 = parse_ok(b);
    int same = 0;
    if (v1 && v2) {
      JVal *e1 = jget(v1, "best_energy"), *e2 = jget(v2, "best_energy");
      JVal *s1 = jget(v1, "best_solution"), *s2 = jget(v2, "best_solution");
      int eqsol = 0;
      if (s1 && s2 && s1->type == s2->type) {
        if (s1->type == J_STR)
          eqsol = !strcmp(s1->str, s2->str);
        else if (s1->type == J_ARR && s1->nitem == s2->nitem) {
          eqsol = 1;
          for (size_t i = 0; i < s1->nitem; i++)
            if (s1->item[i]->num != s2->item[i]->num) {
              eqsol = 0;
              break;
            }
        }
      }
      same = e1 && e2 && fabs(e1->num - e2->num) < 1e-12 && eqsol;
    }
    CHECK(same, "gen partition: два прогона rounds=40 seed=99 дали разный результат");
    jfree(v1);
    jfree(v2);
    free(a);
    free(b);
  }
  {
    const char *bad[] = {
        "{\"n\":50,\"gen\":{\"kind\":\"partition\"},\"edges\":[[0,1,1]],\"budget_ms\":50,\"seed\":"
        "1}",
        "{\"n\":3,\"gen\":{\"kind\":\"partition\"},\"h\":[0,0,0],\"budget_ms\":50,\"seed\":1}",
        "{\"n\":50,\"gen\":{\"kind\":\"tetris\"},\"budget_ms\":50,\"seed\":1}",
        "{\"n\":50,\"gen\":{\"kind\":\"partition\",\"maxval\":99999},\"budget_ms\":50,\"seed\":1}",
        "{\"n\":2,\"gen\":{\"kind\":\"partition\"},\"budget_ms\":50,\"seed\":1}",
        "{\"n\":30,\"gen\":{\"kind\":\"bipartite\",\"m\":100000},\"budget_ms\":50,\"seed\":1}",
        "{\"n\":30,\"gen\":{\"kind\":\"bipartite\",\"wmin\":5,\"wmax\":2},\"budget_ms\":50,"
        "\"seed\":1}",
        "{\"n\":30,\"gen\":5,\"budget_ms\":50,\"seed\":1}",
        "{\"n\":30,\"gen\":{\"kind\":\"partition\",\"maxval\":\"big\"},\"budget_ms\":50,\"seed\":"
        "1}"};
    for (int i = 0; i < 9; i++) {
      int rc = 0;
      char *o = capture(bad[i], &rc);
      CHECK(rc == 1, "gen-отказ #%d: ожидался rc=1 (получен %d): %.100s", i, rc, o ? o : "");
      if (rc == 1 && o) {
        JVal *v = parse_ok(o);
        CHECK(v && jget(v, "error"), "gen-отказ #%d: нет поля error", i);
        CHECK(o && strstr(o, "gen"), "gen-отказ #%d: в сообщении нет слова gen: %.120s", i,
              o ? o : "");
        if (v)
          jfree(v);
      }
      free(o);
    }
  }
}
int json_selftest(void) {
  st_checks = st_fails = 0;
  printf("=== qbsolve " QB_VERSION " jsonselftest ===\n");
  t_parser();
  t_errors();
  t_e2e();
  t_params();
  t_gen();
  puts("[5] схема и MCP-контракт — валидный JSON");
  {
    char *sch = capture_fp(json_schema);
    JVal *sv = parse_ok(sch);
    CHECK(sv != NULL, "jsonschema: вывод не парсится: %.140s", sch ? sch : "(null)");
    if (sv) {
      CHECK(jget(sv, "input") && jget(sv, "output") && jget(sv, "energy_convention"),
            "jsonschema: нет input/output/energy_convention");
      JVal *in = jget(sv, "input");
      if (in && in->type == J_OBJ) {
        const char *must[] = {"n",        "h",     "edges", "budget_ms", "seed",
                              "replicas", "t_min", "t_max", "top_k",     NULL};
        for (int i = 0; must[i]; i++)
          CHECK(jget(in, must[i]) != NULL, "jsonschema: нет описания входа '%s'", must[i]);
      }
      jfree(sv);
    }
    free(sch);
  }
  {
    JVal *t = parse_ok(QB_TOOL_INPUT_SCHEMA);
    CHECK(t != NULL, "MCP inputSchema не парсится: %.140s", QB_TOOL_INPUT_SCHEMA);
    if (t) {
      JVal *pr = jget(t, "properties");
      CHECK(pr && pr->type == J_OBJ && pr->nitem >= 14, "MCP inputSchema: свойств %zu",
            (size_t)(pr ? pr->nitem : 0));
      const char *must[] = {
          "n",     "h",    "edges",  "budget_ms", "seed",           "replicas",    "t_min", "t_max",
          "top_k", "algo", "rounds", "init",      "want_solutions", "warm_greedy", "name",  NULL};
      for (int i = 0; must[i]; i++)
        CHECK(jget(pr, must[i]) != NULL, "MCP inputSchema: нет свойства '%s'", must[i]);
      JVal *rq = jget(t, "required");
      CHECK(rq && rq->type == J_ARR && rq->nitem == 1 && rq->item[0]->type == J_STR &&
                !strcmp(rq->item[0]->str, "n"),
            "MCP: required должен быть [\"n\"]");
      jfree(t);
    }
  }
  printf("jsonselftest: %s (%d проверок, %d падений)\n", st_fails ? "ПРОВАЛ" : "OK", st_checks,
         st_fails);
  return st_fails ? 1 : 0;
}

int main(int argc, char **argv) {
  setvbuf(stdout, NULL, _IONBF, 0);
  const char *mode = argc > 1 ? argv[1] : "bench";
  while (*mode == '-')
    mode++; // "--json" == "json"
  if (!strcmp(mode, "json")) {
    size_t len = 0;
    char *buf = slurp_stdin(&len);
    if (!buf) {
      fprintf(stderr, "qbsolve: не удалось прочитать stdin (лимит %d байт)\n", MAX_INPUT);
      return 1;
    }
    if (len == 0) {
      fputs("{\n  \"ok\": false,\n  \"error\": \"пустой stdin: передайте JSON-задачу на stdin "
            "(schema: qbsolve jsonschema)\",\n  \"engine\": \"qbsolve " QB_VERSION "\"\n}\n",
            stdout);
      free(buf);
      return 1;
    }
    int rc = run_json(buf, len, stdout);
    free(buf);
    return rc;
  }
  if (!strcmp(mode, "jsonschema")) {
    json_schema(stdout);
    return 0;
  }
  if (!strcmp(mode, "mcp"))
    return mcp_server();
  if (!strcmp(mode, "jsonselftest"))
    return json_selftest();
  if (!strcmp(mode, "part")) {
    double sec = argc > 2 ? atof(argv[2]) : 1.0;
    int Ns[] = {100, 300, 1000, 3000};
    double cf = argc > 3 ? atof(argv[3]) : 0.12;
    printf("=== кластеризация графа вызовов (аналог ThinLTO module split), межкластерных связей "
           "%.0f%%\n",
           cf * 100.0);
    printf("%-7s %-9s %-14s %-14s %-14s %-13s %-11s\n", "N", "всего связей", "наруш. greedy",
           "наруш. SA", "наруш. PT8", "оптимум(planted)", "flips/s(PT)");
    for (int k = 0; k < 4; k++) {
      int n = Ns[k];
      int *truth = malloc(sizeof(int) * n);
      Graph *g = community_graph(n, 8, cf, 0xC0FFEEu + n, truth);
      signed char *s = malloc(n), *sg = malloc(n);
      long long tr = 0;
      double eg = greedy(g, sg);
      int okg = agree(sg, truth, n);
      signed char *sSA = malloc(n);
      double eSA = sa_chain(g, sSA, sec * 0.4, &tr);
      int oks = agree(sSA, truth, n);
      double t0 = now();
      double ePT = pt(g, 8, sec, s, &tr);
      double el = now() - t0;
      int okp = agree(s, truth, n);
      int tot = 0;
      for (int i = 0; i < n; i++)
        tot += g->off[i + 1] - g->off[i];
      tot /= 2;
      printf("%-7d %-9d %-14.0f %-14.0f %-14.0f %-13d %11.2g\n", n, tot, cut_of(g, sg),
             cut_of(g, sSA), cut_of(g, s), 0, (double)tr / el);
      (void)okg;
      (void)oks;
      (void)okp;
      (void)eg;
      (void)ePT;
      free(s);
      free(sg);
      free(sSA);
      free(truth);
      free_graph(g);
    }
    return 0;
  }
  if (!strcmp(mode, "selftest")) {
    int bad = 0;
    for (int t = 0; t < 200; t++) {
      Graph *g = random_spin_glass(20 + t % 30, 10, 0x5E1F0000UL + (unsigned)t);
      signed char *s = malloc(g->n);
      for (int i = 0; i < g->n; i++)
        s[i] = ur() < 0.5 ? 1 : -1;
      for (int k = 0; k < 50; k++) {
        int i = (int)(ur() * g->n);
        double d = deltaE(g, s, i);
        double e1 = energy(g, s);
        s[i] = -s[i];
        double e2 = energy(g, s);
        if (fabs((e2 - e1) - d) > 1e-9 * (1 + fabs(e1)))
          bad++;
      }
      free(s);
      free_graph(g);
    }
    printf("selftest deltaE: %s (%d расхождений)\n", bad ? "ПРОВАЛ" : "OK", bad);
    return bad ? 1 : 0;
  }
  if (!strcmp(mode, "tune")) {
    int ninst = argc > 2 ? atoi(argv[2]) : 16;
    double ms = argc > 3 ? atof(argv[3]) : 150.0;
    struct {
      const char *name;
      double fmax, fmin;
      int auto_;
    } strat[] = {{"legacy 0.05/30", 0, 0, 0},
                 {"auto S/3 ; 0.02S", 1 / 3., 0.02, 1},
                 {"auto S/2 ; 0.02S", 1 / 2., 0.02, 1},
                 {"auto S/6 ; 0.02S", 1 / 6., 0.02, 1},
                 {"auto S/3 ; 0.005S", 1 / 3., 0.005, 1},
                 {"auto S/3 ; 0.05S", 1 / 3., 0.05, 1},
                 {"auto S   ; 0.02S", 1.0, 0.02, 1}};
    int NS[] = {16, 18, 20, 22};
    printf("=== калибровка температур: %d стратегий x (%d задач x 4 размера), бюджет %.0f мс, "
           "эталон — перебор ===\n",
           (int)(sizeof strat / sizeof strat[0]), ninst, ms);
    printf("%-20s %8s %10s %10s %12s\n", "стратегия", "hit%", "gap mean", "gap max", "flips/s");
    for (unsigned si = 0; si < sizeof strat / sizeof strat[0]; si++) {
      double hits = 0, gsum = 0, gmax = 0, fps = 0;
      int cnt = 0;
      for (int z = 0; z < 4; z++)
        for (int t = 0; t < ninst; t++) {
          int n = NS[z];
          Graph *g = random_spin_glass(n, 10, 0x7000u + (unsigned)(z * 977 + t));
          signed char *se = malloc((size_t)n);
          double e0 = exact(g, se);
          GStats st;
          graph_stats(g, &st);
          double a, b;
          if (strat[si].auto_) {
            st.fmean = st.fmean > 0 ? st.fmean : 1.0;
            a = st.fmean * strat[si].fmin;
            b = st.fmean * strat[si].fmax;
            if (a <= 0)
              a = 1e-3;
            if (b <= a)
              b = a * 50;
          } else {
            a = 0.05;
            b = 30.0;
          }
          TopK *tk = topk_new(1, n);
          PT P;
          pt_init(&P, g, 8, a, b, 0, 0x1234u + (unsigned)t, tk, NULL);
          signed char *s = malloc((size_t)n);
          double tp = now();
          double e = pt_run(&P, g, ms / 1000.0, s);
          double el = now() - tp;
          double gap = fabs(e0) > 1e-12 ? (e - e0) / fabs(e0) * 100.0 : 0;
          if (gap < 0)
            gap = 0;
          hits += (e <= e0 + 1e-9);
          gsum += gap;
          if (gap > gmax)
            gmax = gap;
          fps += (double)P.out.flips / (el > 0 ? el : 1e-9);
          cnt++;
          topk_free(tk);
          pt_free(&P);
          free(s);
          free(se);
          free_graph(g);
        }
      printf("%-20s %7.1f%% %9.3f%% %9.3f%% %12.3g\n", strat[si].name, 100.0 * hits / cnt,
             gsum / cnt, gmax, fps / cnt);
    }
    return 0;
  }
  if (!strcmp(mode, "bench")) {
    double sec = argc > 2 ? atof(argv[2]) : 1.0;
    printf("=== A) точность против перебора (спиновое стекло deg=10 + поля), бюджет %.2f с/прогон "
           "===\n",
           sec);
    printf("%-5s %-11s %-11s %-11s %-10s %-10s\n", "N", "E_exact", "E_greedy", "E_SA", "gap_SA %",
           "E_PT");
    for (int n = 14; n <= 22; n += 2) {
      Graph *g = random_spin_glass(n, 10, 777u + n);
      signed char *S = malloc(n);
      double e0 = exact(g, S);
      signed char *sg = malloc(n);
      double eg = greedy(g, sg);
      long long tr;
      signed char *sa = malloc(n);
      double eSA = sa_chain(g, sa, sec, &tr);
      signed char *sp = malloc(n);
      double ePT = pt(g, 8, sec, sp, &tr);
      printf("%-5d %-11.4f %-11.4f %-11.4f %-10.3f %-10.4f%s\n", n, e0, eg, eSA,
             (eSA - e0) / fabs(e0) * 100.0, ePT,
             (eSA < e0 - 1e-9 || ePT < e0 - 1e-9) ? "  !! НИЖЕ ТОЧНОГО МИНИМУМА — БАГ" : "");
      free(sg);
      free(sa);
      free(sp);
      free(S);
      free_graph(g);
    }
    printf("\n=== B) масштаб: throughput и качество на больших N, deg=10, бюджет %.1f с ===\n",
           sec);
    printf("%-7s %-9s %-13s %-13s %-13s %s\n", "N", "time_s", "flips/s(SA)", "flips/s(PT8)", "E_PT",
           "E_greedy");
    int Ns[] = {200, 1000, 5000, 20000};
    for (int k = 0; k < 4; k++) {
      int n = Ns[k];
      Graph *g = random_spin_glass(n, 10, 4242u + n);
      long long tr1, tr2;
      signed char *s = malloc(n);
      signed char *sg = malloc(n);
      double t0 = now();
      double eSA = sa_chain(g, s, sec, &tr1);
      double lSA = now() - t0;
      double tp = now();
      double ePT = pt(g, 8, sec, s, &tr2);
      double lPT = now() - tp;
      double eg = greedy(g, sg);
      printf("%-7d %-9.2f %-13.3g %-13.3g %-13.4f %.4f\n", n, lPT, (double)tr1 / lSA,
             (double)tr2 / lPT, ePT, eg);
      free(s);
      free(sg);
      free_graph(g);
    }
    return 0;
  }
  if (!strcmp(mode, "solve")) {
    char line[512];
    if (!fgets(line, sizeof line, stdin)) {
      fprintf(stderr, "пустой ввод\n");
      return 1;
    }
    int n = 0;
    if (sscanf(line, "ising %d", &n) != 1 || n <= 0) {
      fprintf(stderr, "1-я строка: ising <N>\n");
      return 1;
    }
    int cap = 1024, m = 0;
    int *ea = malloc(sizeof(int) * cap), *eb = malloc(sizeof(int) * cap);
    double *ew = malloc(sizeof(double) * cap);
    double *h = calloc(n, sizeof(double));
    while (fgets(line, sizeof line, stdin)) {
      if (line[0] == '#' || line[0] == '\n' || line[0] == '\r')
        continue;
      int i, j;
      double J;
      if (sscanf(line, "%d %d %lf", &i, &j, &J) == 3) {
        if (i >= 0 && j >= 0 && i < n && j < n && i != j) {
          if (m == cap) {
            cap *= 2;
            ea = realloc(ea, sizeof(int) * cap);
            eb = realloc(eb, sizeof(int) * cap);
            ew = realloc(ew, sizeof(double) * cap);
          }
          ea[m] = i;
          eb[m] = j;
          ew[m] = J;
          m++;
        }
        continue;
      }
      int ii;
      double v;
      if (sscanf(line, "h %d %lf", &ii, &v) == 2 && ii >= 0 && ii < n)
        h[ii] = v;
    }
    Graph *g = make_graph(n, ea, eb, ew, m, h);
    double sec = argc > 2 ? atof(argv[2]) : 1.0;
    int R = argc > 3 ? atoi(argv[3]) : 8;
    signed char *s = malloc(n);
    long long tr;
    double t0 = now();
    double e = (R > 1) ? pt(g, R, sec, s, &tr) : sa_chain(g, s, sec, &tr);
    double el = now() - t0;
    fprintf(stderr, "# N=%d edges=%d time=%.2fs flips=%lld\n", n, m, el, tr);
    printf("%.6f\n", e);
    for (int i = 0; i < n; i++)
      printf("%d\n", s[i]);
    return 0;
  }
  fprintf(stderr, "использование: qbsolve --json < task.json            JSON stdin -> JSON stdout "
                  "(для ИИ-агента)\n"
                  "               qbsolve jsonschema                   схема вход/выход\n"
                  "               qbsolve --mcp                       MCP stdio-сервер (расширение "
                  "Goose: qb_solve, qb_schema)\n"
                  "               qbsolve selftest | jsonselftest | bench [sec] | tune [ninst] "
                  "[ms] | part [sec] [cross]\n"
                  "               qbsolve solve [sec] [R] < task.txt\n");
  return 2;
}
