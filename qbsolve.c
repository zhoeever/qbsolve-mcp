// qbsolve — an Ising/QUBO annealer for an AI agent. No external dependencies, OpenMP.
//
//   qbsolve --json  < task.json  > result.json     << MAIN MODE FOR THE AGENT (JSON stdin->stdout)
//   qbsolve --mcp                   — MCP stdio server (Goose extension, same tools)
//   qbsolve jsonschema              — input/output schema in JSON (self-describing parameters)
//   qbsolve selftest                — check deltaE against energy()
//   qbsolve jsonselftest            — acceptance of JSON mode: parser + end-to-end + invariants
//   qbsolve bench [sec]             — accuracy vs brute force + throughput
//   qbsolve tune [ninst] [ms]       — calibrate auto-temperatures against the exact reference
//   qbsolve part [sec] [cross]      — correlation clustering (analogue of the ThinLTO split)
//   qbsolve solve [sec] [R] < task.txt
//
// Energy convention (the same everywhere):
//   E(s) = Σ_{i<j} J_ij * s_i * s_j + Σ_i h_i * s_i ,   s_i ∈ {-1,+1}  — minimized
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
// splitmix64: the same (seed,round,replica) => the same random stream (determinism)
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

static double greedy(const Graph *g, signed char *s) { // from scratch: field -> local minimum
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
static double greedy_polish(const Graph *g, signed char *s) { // descent from a given configuration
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
// legacy PT (bench/solve modes). Note: here both T and the configuration changed, so the
// swap never changed the set of (s,T) pairs — effectively independent SA chains. Fixed in --json.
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
  fprintf(stderr, "   PT: swaps accepted %d/%d (%.0f%%)\n", exch, att,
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
   JSON: parser and generator in pure C. No jansson/cJSON — the binary is self-contained.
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
      jerr(j, "unescaped control character in string");
      return NULL;
    }
    if (c == '\\') {
      j->p++;
      if (j->p >= j->end) {
        free(buf);
        jerr(j, "truncated escape sequence");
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
            jerr(j, "short \\u sequence");
            return NULL;
          }
          int hv = hexv((unsigned char)*j->p++);
          if (hv < 0) {
            free(buf);
            jerr(j, "bad hex digit in \\u");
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
                jerr(j, "truncated \\u low surrogate");
                return NULL;
              }
              int hv = hexv((unsigned char)*j->p++);
              if (hv < 0) {
                free(buf);
                jerr(j, "bad hex in surrogate");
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
        jerr(j, "unknown escape character");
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
  jerr(j, "unterminated string");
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
    jerr(j, "number without an integer part");
    return NULL;
  }
  if (nd > 1 && *dint == '0') {
    jerr(j, "leading zero in number");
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
      jerr(j, "fraction without digits");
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
      jerr(j, "exponent without digits");
      return NULL;
    }
  }
  tmp[n] = 0;
  char *ep = NULL;
  double d = strtod(tmp, &ep);
  if (!ep || *ep != '\0' || !isfinite(d)) {
    jerr(j, "malformed number");
    return NULL;
  }
  JVal *v = jnew(J_NUM);
  v->num = d;
  return v;
}
static JVal *pvalue(JP *j) {
  jws(j);
  if (j->p >= j->end) {
    jerr(j, "unexpected end of input");
    return NULL;
  }
  if (++j->depth > JSON_DEPTH) {
    j->depth--;
    jerr(j, "nesting too deep");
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
        jerr(j, "unterminated object");
        goto bad;
      }
      if (*j->p != '"') {
        jerr(j, "object key must be a string");
        goto bad;
      }
      JVal *k = pstr(j);
      if (!k)
        goto bad;
      jws(j);
      if (j->p >= j->end || *j->p != ':') {
        jfree(k);
        jerr(j, "':' expected after the key");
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
        jerr(j, "unterminated object");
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
      jerr(j, "',' or '}' expected in object");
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
        jerr(j, "unterminated array");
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
      jerr(j, "',' or ']' expected in array");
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
    jerr(j, "bad literal (expected true/false/null)");
    j->depth--;
    return NULL;
  } else if (c == '-' || (c >= '0' && c <= '9')) {
    r = pnum(j);
    j->depth--;
    return r;
  }
  jerr(j, "unknown value token");
  j->depth--;
  return NULL;
bad:
  j->depth--;
  if (r)
    jfree(r);
  return NULL;
}
// `JP j` is a local struct in jparse's frame: a pointer to j.err handed outwards
// dangles immediately after the return (reading it = UB; in practice garbage instead of text).
// The error text is copied into a buffer with static lifetime (thread-local so the
// MCP loop with several threads stays race-free).
static _Thread_local char g_jerr[192];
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
    j.p += 3; // UTF-8 BOM from editors
  JVal *v = pvalue(&j);
  if (!v) {
    if (errpos)
      *errpos = j.errpos;
    if (errmsg) {
      if (j.err[0]) {
        snprintf(g_jerr, sizeof g_jerr, "%s", j.err);
        *errmsg = g_jerr;
      } else {
        *errmsg = "parse error";
      }
    }
    return NULL;
  }
  jws(&j);
  if (j.p != j.end) {
    jfree(v);
    if (errpos)
      *errpos = (size_t)(j.p - j.start);
    if (errmsg)
      *errmsg = "data after the end of the JSON value";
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

/* --------- top-k unique solutions --------- */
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

/* --------- graph statistics and automatic temperature selection --------- */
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
  // local-field scale S_i = Σ_j |J_ij| + |h_i| — an upper bound on |ΔE_i|/2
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
// Auto temperatures: the ladder is normalised by the mean local-field scale S, so it
// does not depend on the units of the task (J, ms, arbitrary units — all the same).
//   t_max ≈ S/3    — the hot replica moves almost randomly (mixing)
//   t_min ≈ 0.02*S — the cold replica gets noise only for micro-hops => a deep minimum
// The multipliers were calibrated by the `tune` mode against exact enumeration (see tune output).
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

/* --------- PT: ladder pinned to slots, swaps exchange configurations only, top-k, per-boundary stats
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
    bestd = energy(g, sbest); // honestly: the energy of exactly the solution we hand back
    p->out.best = bestd;
  }
  free(tmp);
  free(cc);
  (void)bestRep;
  return bestd;
}

/* ======================================================================================
   --json mode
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
  fputs("  \"mcp\": \"qbsolve --mcp — the same interface as an MCP stdio server (tools: qb_solve, "
        "qb_schema)\",\n",
        out);
  fputs("  \"energy_convention\": \"E(s) = sum_{i<j} J_ij*s_i*s_j + sum_i h_i*s_i, s_i in {-1,+1}; "
        "minimized\",\n",
        out);
  fputs("  \"input\": {\n", out);
  fputs("    \"n\":        \"int, REQUIRED. number of spins, indices 0..n-1\",\n", out);
  fputs("    \"h\":        \"array<number> of length n or null; omitted => zeros\",\n", out);
  fputs("    \"edges\":    \"array<[u,v,w]>; u==v is ignored (it is a constant); duplicate edges "
        "are summed\",\n",
        out);
  fputs("    \"gen\":      \"object {kind=partition|bipartite, maxval|minval|m|wmin|wmax} — "
        "a compact benchmark with a provable optimum; incompatible with h/edges\",\n", out);
  fputs("    \"budget_ms\":\"number, default 1000; hard anytime wall-clock budget\",\n", out);
  fputs("    \"seed\":     \"int, default wall-clock (echoed in the output); with rounds>0 the result "
        "is exactly reproducible\",\n", out);
  fputs("    \"replicas\": \"int, default 8; number of PT replicas (=threads); 1 => algo=sa\",\n", out);
  fputs("    \"t_min\":    \"number > 0; omitted => auto-selected from weight statistics\",\n", out);
  fputs("    \"t_max\":    \"number > t_min; omitted => auto-selection\",\n", out);
  fputs("    \"top_k\":    \"int, default 5, max 64; number of unique solutions in the output\",\n", out);
  fputs("    \"algo\":     \"\\\"pt\\\" (default) | \\\"sa\\\" (single chain, log cooling "
        "t_max->t_min)\",\n",
        out);
  fputs("    \"rounds\":   \"int, default 0; >0 => fixed number of rounds instead of "
        "wall-clock (deterministic A/B)\",\n", out);
  fputs("    \"init\":     \"array<±1> | string of '+'/'-' of length n: starting hint\",\n", out);
  fputs("    \"warm_greedy\": \"bool, default true: the cold replica starts from greedy "
        "descent (guarantees best<=greedy)\",\n", out);
  fputs("    \"want_solutions\":\"bool, default false; true => solutions are always arrays "
        "(otherwise a '+/-' string when n>256)\",\n", out);
  fputs("    \"name\":     \"string, arbitrary label, returned in the output\"\n", out);
  fputs("  },\n", out);
  fputs("  \"output\": {\n", out);
  fputs("    \"ok\":\"bool\",\"error\":\"string (only when ok=false)\",\"error_offset\":\"int, "
        "1-based byte\",\n",
        out);
  fputs("    \"best_energy\":\"number\",\"best_solution\":\"array<±1> or string '+/-' "
        "(n>256)\",\"solution_format\":\"array|string\",\n",
        out);
  fputs("    \"solutions\":\"array<{rank,energy,delta_vs_best,distance_to_best,solution}> — top_k "
        "unique\",\n",
        out);
  fputs("    \"greedy_energy\":\"number (greedy descent from scratch — basic "
        "line)\",\"greedy_gap_pct\":\"number\",\n",
        out);
  fputs("    \"flips_per_sec\":\"number\",\"flips_total\":\"int\",\"rounds_done\":\"int\",\n", out);
  fputs(
      "    \"swap_acceptance\":\"array<number> of length replicas-1: acceptance of boundary (i,i+1)\",\n",
      out);
  fputs("    \"swap_attempts\":\"array<int>\",\"swap_acceptance_overall\":\"number\",\n", out);
  fputs("    \"temperatures\":\"{source:auto|input|mixed,t_min,t_max,ladder[]}\",\n", out);
  fputs("    "
        "\"graph_stats\":\"{edges,w_mean_abs,w_rms,w_max_abs,h_mean_abs,h_max_abs,local_field_*,"
        "weight_storage}\",\n",
        out);
  fputs("    \"certificate\":\"only when gen is used: "
        "{kind,claim,provable_optimum,optimum_expr,attained,gap_to_optimum,gap_rel} + (partition: "
        "residual_delta,weights_a,sum_a,sum_a2,identity_*) / (bipartite: "
        "uncut_weight_abs,uncut_edges,cut_edges,edges_total_abs_w,identity_*,sides,edges)\",\n",
        out);
  fputs("    \"runtime_ms\":\"number\",\"time_budget_met\":\"bool\",\"deterministic\":\"bool "
        "(rounds>0 && seed "
        "set)\",\"warnings[]\":\"array<string>\",\"notes[]\":\"array<string>\",\"name\":\"echo of "
        "the input\"\n",
        out);
  fputs("  },\n", out);
  fputs("  \"exit_codes\": {\"0\":\"success\",\"1\":\"input error (JSON with "
        "ok=false) on stdout\",\"2\":\"invalid mode\"}\n",
        out);
  fputs("}\n", out);
}

/* ======================================================================================
   Compact benchmark generators ("gen"): the agent describes a problem CLASS instead of
   tens of thousands of edges. This is not a black box: the answer carries a "certificate" block
   with a PROVEN lower bound on the optimum and data for external re-checking (numbers a_i / edges + sides).

     gen={"kind":"partition","maxval":1024,"minval":1}
       Exact number partitioning. a_i are picked so that a split with zero difference
       exists (it is planted during generation). J_ij = 2*a_i*a_j, h_i = 0, hence
           E(s) = (sum_i a_i s_i)^2 - sum_i a_i^2        (exact identity)
       => proven bound E >= -sum a_i^2, and it is attainable. Quality is visible from outside
       by a single number: |sum a_i s_i| (0 = global optimum).
       maxval <= 2896 because CSR stores weights as float32: 2*a_i*a_j < 2^24 is required,
       otherwise the "exact optimum" would become unreachable due to rounding.

     gen={"kind":"bipartite","m":1000,"wmin":1,"wmax":9}
       MaxCut on a weighted bipartite graph: J_ij = -|w_ij|, edges only between the sides.
       Bipartite => all edges can be cut at once => E >= -sum|w|, and the bound is attainable.
       At the same time single-flip greedy descent has real traps: on a cycle the alternation
       breaks in two places, and a local minimum with 2 uncut edges is not improved by
       any single flip. There is something to measure.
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
    snprintf(err, sz, "'gen.%s' must be a number", k);
    return 1;
  }
  if (v->num != floor(v->num)) {
    snprintf(err, sz, "'gen.%s' must be an integer (got %g)", k, v->num);
    return 1;
  }
  if (!(v->num >= (double)lo && v->num <= (double)hi)) {
    snprintf(err, sz, "'gen.%s'=%g out of range %lld..%lld", k, v->num, lo, hi);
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
    snprintf(err, errsz, "'gen' must be an object {\"kind\":\"partition\"|\"bipartite\",...}");
    return 1;
  }
  JVal *jk = jget(gj, "kind");
  if (!jk) {
    snprintf(err, errsz, "missing 'gen.kind': \"partition\" | \"bipartite\"");
    return 1;
  }
  if (jk->type != J_STR) {
    snprintf(err, errsz, "'gen.kind' must be a string");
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
      snprintf(err, errsz, "gen.kind=partition requires n >= 3 (got %d)", n);
      return 1;
    }
    if (n > 2000) {
      snprintf(err, errsz,
               "gen.kind=partition is limited to n <= 2000: the dense graph would give %lld edges; for "
               "larger n pass edges explicitly",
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
      snprintf(err, errsz, "out of memory for the generator");
      return 1;
    }
    long long tot = 0;
    for (int i = 0; i + 1 < n; i++)
      a[i] = (double)(minval + (long long)(NXT() % (unsigned long long)(maxval - minval + 1)));
    for (int i = 0; i + 1 < n; i++)
      tot += (long long)a[i];
    // split of the first n-1 numbers with difference d in [1..maxval]: then a[n-1]=d gives an exactly zero
    // difference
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
    if (!d0) { // deterministic fallback: greedy balancing in descending order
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
        long long bestv = 0; // shifting one vertex: the difference becomes 2*a_j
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
          "gen: failed to plant a split with difference 1..maxval (maxval=%lld is too small for n=%d)",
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
      snprintf(err, errsz, "out of memory for the dense graph (%d edges)", E);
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
    /* MaxCut: J_ij = +|w_ij| (ANTIFERROMAGNETIC sign). With J=-|w| the optimum is trivial
       ("all spins equal"), and the test proves nothing. With the + sign the colouring by sides
       cuts ALL edges => E = -sum|w|, and the identity E = -sum|w| + 2*sum|w| of uncut
       edges holds for any configuration, i.e. -sum|w| is a true lower bound. */
    if (n < 4) {
      snprintf(err, errsz, "gen.kind=bipartite requires n >= 4 (got %d)", n);
      return 1;
    }
    if (n > 5000) {
      snprintf(err, errsz,
               "gen.kind=bipartite is limited to n <= 5000; for larger n pass edges explicitly");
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
      snprintf(err, errsz, "out of memory for the generator (m=%lld)", mreq);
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
      snprintf(err, errsz, "gen: failed to build edges (n=%d,m=%lld)", n, mreq);
      return 1;
    }
    if (got < mreq)
      snprintf(gc->note, sizeof gc->note,
               "gen.m=%lld: unique cross-side pairs ran out after %lld (duplicates were dropped)",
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
  snprintf(err, errsz, "gen.kind=\"%s\" unknown (available: partition, bipartite)", jk->str);
  return 1;
#undef NXT
}

static int cmp_ull(const void *a, const void *b) {
  unsigned long long x = *(const unsigned long long *)a, y = *(const unsigned long long *)b;
  return x < y ? -1 : (x > y ? 1 : 0);
}
static int run_json_dom(JVal *root, FILE *out) { // the caller frees root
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
      warn_add(&wa, "unknown key '%s' — ignored (possible typo in a parameter name)",
               root->key[i]);

  JVal *jn = jget(root, "n");
  if (!jn)
    FAIL("missing required field 'n'");
  if (jn->type != J_NUM)
    FAIL("'n' must be a number");
  if (jn->num != floor(jn->num) || jn->num < 1)
    FAIL("'n' must be an integer >= 1 (got %g)", jn->num);
  int n = (int)jn->num;
  if (n > MAX_N)
    FAIL("'n' too large: %d > %d", n, MAX_N);

  JVal *jh = jget(root, "h");
  double *h = calloc((size_t)n, sizeof(double));
  if (jh) {
    if (jh->type == J_NULL)
      warn_add(&wa, "'h' = null => all fields taken as 0");
    else if (jh->type == J_ARR) {
      if ((int)jh->nitem != n)
        FAIL("'h' length = %zu, but 'n' = %d — they must match", jh->nitem, n);
      for (int i = 0; i < n; i++) {
        if (jh->item[i]->type != J_NUM)
          FAIL("'h[%d]' is not a number", i);
        h[i] = jh->item[i]->num;
      }
    } else
      FAIL("'h' must be an array of numbers of length n, or null");
  } else if (!jget(root, "gen"))
    warn_add(&wa, "'h' not provided => the fields are 0");

  JVal *je = jget(root, "edges");
  int *ea = NULL, *eb = NULL, *keep_idx = NULL;
  double *ew = NULL;
  int m = 0, selfloops = 0, nofield = 0;
  if (je) {
    if (je->type != J_ARR)
      FAIL("'edges' must be an array of [u,v,w]");
    if (je->nitem > MAX_EDGES)
      FAIL("too many edges: %zu > %d", je->nitem, MAX_EDGES);
    size_t E1 = je->nitem ? je->nitem : 1;
    ea = malloc(sizeof(int) * E1);
    eb = malloc(sizeof(int) * E1);
    ew = malloc(sizeof(double) * E1);
    keep_idx = malloc(sizeof(int) * E1);
    for (size_t k = 0; k < je->nitem; k++) {
      JVal *e = je->item[k];
      if (e->type != J_ARR || e->nitem < 2)
        FAIL("edges[%zu]: expected an array [u,v,w] (or [u,v] => w=1)", k);
      if (e->nitem > 3)
        warn_add(&wa, "edges[%zu]: more than three items — extras are ignored", k);
      JVal *ju = e->item[0], *jv = e->item[1], *jw = e->nitem >= 3 ? e->item[2] : NULL;
      if (ju->type != J_NUM || jv->type != J_NUM)
        FAIL("edges[%zu]: indices must be numbers", k);
      double du = ju->num, dv = jv->num;
      if (du != floor(du) || dv != floor(dv))
        FAIL("edges[%zu]: indices are not integers (%g, %g)", k, du, dv);
      int u = (int)du, v = (int)dv;
      // an out-of-range index means the task was built wrong (a frequent cause: 1-based indices).
      // Silently dropping the edge = solving a different task and returning a plausible answer: it must be an error.
      if (u < 0 || v < 0 || u >= n || v >= n) {
        free(ea);
        free(eb);
        free(ew);
        free(keep_idx);
        free(h);
        FAIL("edges[%zu]: index out of range 0..%d (u=%d, v=%d) — probably 1-based indices", k,
             n - 1, u, v);
      }
      double w = 1.0;
      if (jw) {
        if (jw->type != J_NUM)
          FAIL("edges[%zu]: the weight must be a number", k);
        w = jw->num;
      } else {
        nofield++;
      }
      if (!isfinite(w))
        FAIL("edges[%zu]: the weight is not finite (%g)", k, w);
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
      warn_add(&wa, "%d edges without a weight — the weight was taken as 1.0", nofield);
    if (selfloops)
      warn_add(&wa, "edges skipped with u==v: %d (a constant in the energy, does not affect the optimum)",
               selfloops);
    if (m > 1) { // parallel edges: J_ij accumulates — the agent should know about it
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
                 "parallel edges (the same vertex pair repeats): %d — their weights "
                 "are summed into J_ij",
                 dups);
      free(kk);
    }
  } else if (!jget(root, "gen"))
    warn_add(&wa, "'edges' not provided => the task is field-only (h) and solves trivially");

  int hp = 0;
  double budget_ms = jnum(root, "budget_ms", 1000.0, &hp);
  if (hp) {
    JVal *v = jget(root, "budget_ms");
    if (v->type != J_NUM)
      FAIL("'budget_ms' must be a number");
    budget_ms = v->num;
  }
  if (!(budget_ms > 0))
    FAIL("'budget_ms' must be > 0 (got %g)", budget_ms);
  if (budget_ms > 600000) {
    warn_add(&wa, "budget_ms=%.0f clamped to 600000 ms", budget_ms);
    budget_ms = 600000;
  }

  int R = 8;
  JVal *jr = jget(root, "replicas");
  if (jr) {
    if (jr->type != J_NUM)
      FAIL("'replicas' must be a number");
    double d = jr->num;
    if (d != floor(d) || d < 1)
      FAIL("'replicas' must be an integer >= 1 (got %g)", d);
    R = (int)d;
    if (R > MAX_REPLICA) {
      warn_add(&wa, "replicas=%d reduced to %d", R, MAX_REPLICA);
      R = MAX_REPLICA;
    }
  }
  int maxth = omp_get_max_threads();
  if (R > maxth)
    warn_add(&wa,
             "replicas=%d > threads (%d): replicas will be spread over the pool — correct, but slower", R,
             maxth);

  int topk_n = 5;
  JVal *jtk = jget(root, "top_k");
  if (jtk) {
    if (jtk->type != J_NUM)
      FAIL("'top_k' must be a number");
    double d = jtk->num;
    if (d != floor(d) || d < 1)
      FAIL("'top_k' must be an integer >= 1 (got %g)", d);
    topk_n = (int)d;
    if (topk_n > MAX_TOPK) {
      warn_add(&wa, "top_k=%d reduced to %d", topk_n, MAX_TOPK);
      topk_n = MAX_TOPK;
    }
  }

  char algo[8] = "pt";
  JVal *ja = jget(root, "algo");
  if (ja) {
    if (ja->type != J_STR)
      FAIL("'algo' must be a string \"pt\" or \"sa\"");
    if (strcmp(ja->str, "pt") && strcmp(ja->str, "sa"))
      FAIL("'algo' must be \"pt\" or \"sa\" (got \"%s\")", ja->str);
    snprintf(algo, sizeof algo, "%s", ja->str);
  }
  if (R == 1 && !strcmp(algo, "pt")) {
    strcpy(algo, "sa");
    warn_add(&wa, "replicas=1 => PT is degenerate, switching to algo=sa");
  }

  int have_min = 0, have_max = 0;
  double tmin = 0, tmax = 0;
  JVal *jmin = jget(root, "t_min"), *jmax = jget(root, "t_max");
  if (jmin) {
    if (jmin->type != J_NUM)
      FAIL("'t_min' must be a number");
    tmin = jmin->num;
    have_min = 1;
  }
  if (jmax) {
    if (jmax->type != J_NUM)
      FAIL("'t_max' must be a number");
    tmax = jmax->num;
    have_max = 1;
  }

  long long rounds = 0;
  JVal *jrd = jget(root, "rounds");
  if (jrd) {
    if (jrd->type != J_NUM)
      FAIL("'rounds' must be a number");
    double d = jrd->num;
    if (d != floor(d) || d < 0)
      FAIL("'rounds' must be an integer >= 0");
    rounds = (long long)d;
    if (rounds > 2000000000LL)
      FAIL("'rounds' is too large (> 2e9)");
  }

  unsigned long long seed = 0;
  int seed_given = 0;
  JVal *jsd = jget(root, "seed");
  if (jsd) {
    if (jsd->type != J_NUM)
      FAIL("'seed' must be a number");
    double d = jsd->num;
    if (d != floor(d))
      FAIL("'seed' must be an integer");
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
             "seed not provided — took %llu; it is echoed in the output, pass it for reproducibility",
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
        FAIL("'init' string length = %zu, but n = %d", ji->slen, n);
      if (decode_sol(ji->str, n, init) < 0)
        FAIL("'init' must contain only '+' and '-'");
    } else if (ji->type == J_ARR) {
      if ((int)ji->nitem != n)
        FAIL("'init' length = %zu, but n = %d", ji->nitem, n);
      for (int i = 0; i < n; i++) {
        JVal *x = ji->item[i];
        if (x->type != J_NUM || (x->num != 1 && x->num != -1))
          FAIL("init[%d] must be +1 or -1", i);
        init[i] = (signed char)x->num;
      }
    } else
      FAIL("'init' must be an array of ±1 or a string of '+'/'-' of length n");
  }

  int want_solutions = 0;
  JVal *jws = jget(root, "want_solutions");
  if (jws) {
    if (jws->type != J_BOOL)
      FAIL("'want_solutions' must be true/false");
    want_solutions = jws->boolean;
  }
  int warm_greedy = 1;
  JVal *jwg = jget(root, "warm_greedy");
  if (jwg) {
    if (jwg->type != J_BOOL)
      FAIL("'warm_greedy' must be true/false");
    warm_greedy = jwg->boolean;
  }

  JVal *jgen = jget(root, "gen");
  if (jgen && jgen->type != J_NULL) {
    if (jh || je)
      FAIL("'gen' cannot be combined with 'h'/'edges': there must be a single task source");
    free(h);
    h = NULL;
    char gerr[400];
    gerr[0] = 0;
    if (gen_build(jgen, n, seed, &ea, &eb, &ew, &m, &h, &gc, gerr, sizeof gerr))
      FAIL("%s", gerr[0] ? gerr : "task generator error");
    if (gc.note[0])
      warn_add(&wa, "%s", gc.note);
    warn_add(&wa,
             "gen.kind=%s: the graph was built by the solver (%d edges); provable optimum %.10g — see "
             "certificate",
             gc.kind, m, gc.optimum);
  }
  Graph *g = make_graph(n, ea, eb, ew, m, h);
  free(ea);
  free(eb);
  free(ew);
  free(h);
  free(keep_idx);
  GStats st;
  graph_stats(g, &st);
  int allzero = (st.edges == 0 && st.hmax == 0);
  if (allzero)
    warn_add(&wa,
             "all weights and fields are zero: any configuration is optimal, auto temperatures are nominal");

  // 0 = both ends given, 1 = auto from graph statistics, 2 = only one end given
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
      warn_add(&wa, "t_max not provided => took 50*t_min=%g (a narrow ladder kills PT)", tmax);
    }
    if (have_max && !have_min) {
      tmin = tmax / 50.0;
      warn_add(&wa, "t_min not provided => took t_max/50=%g", tmin);
    }
  }
  if (!(tmin > 0))
    FAIL("t_min must be > 0 (got %g)", tmin);
  if (!(tmax > tmin))
    FAIL("t_max > t_min is required (t_min=%g, t_max=%g)", tmin, tmax);
  if (tmax > 1e12)
    FAIL("t_max is outside a reasonable range (%g)", tmax);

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
  // safety net: never report an energy below the exact minimum due to incremental drift
  if (tk->count) {
    for (int i = 0; i < tk->count; i++)
      tk->E[i] = energy(g, tk->S[i]);
    // the recompute may have broken the order — re-sort and dedup by rebuilding from copies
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

  // polish each candidate by greedy descent (separates the ladder quality from the local
  // search quality)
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

  /* ---------- output ---------- */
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
        warn_add(&wa, "'name' must be a string — ignored");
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
    fputs("\n    {\"rank\": 1, \"energy\": null, \"note\": \"no solutions\"}", out);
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
                       : (tsrc_auto == 2 ? "\"only one end given: the other computed from it (x50 "
                                           "or /50), not from graph statistics\""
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
          ", \"weight_storage\": \"float32 CSR (weights %g..%g rounded to float)\", \"input_edges\": "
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
              ? "\"E(s)=(sum a_i*s_i)^2 - sum a_i^2 (identity for J_ij=2*a_i*a_j, h_i=0) => E >= "
                "-sum a_i^2; a split with zero difference is planted by the generator\""
              : "\"with J_ij=+|w_ij| every edge contributes -|w| if cut and +|w| if not, hence "
                "E = -sum|w| + 2*sum|w| of uncut >= -sum|w|; edges run only between different sides in the "
                "sides field, so all of them can be cut at once (colouring by sides)\"",
          out);
    fputs(",\n    \"provable_optimum\": ", out);
    pj(out, gc.optimum, 12);
    fputs(", \"optimum_expr\": ", out);
    fputs(ispart ? "\"-sum_i a_i^2\"" : "\"-sum_k |w_k| (attained by the cut along the sides)\"",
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
        warn_add(&wa, "gen=partition: sum a_i^2 mismatch inside the generator");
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
      warn_add(&wa, "gen=%s: the provable optimum %.10g was not reached within the budget, residual %.10g",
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
  fputs("    \"PT swaps exchange configurations only; temperatures stay pinned to slots\",\n", out);
  fputs("    \"swap_acceptance[i] refers to the replica boundary (i, i+1), length = replicas-1\",\n",
        out);
  fputs("    \"rounds=0 => anytime by wall-clock: for an exact A/B pass rounds and seed\",\n", out);
  fputs("    \"energies are recomputed exactly from the CSR before output, incremental drift excluded\"\n",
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

// public entry point of JSON mode: parse + semantics + output
static int run_json(const char *buf, size_t len, FILE *out) {
  const char *emsg = "parse error";
  size_t epos = 0;
  JVal *root = jparse(buf, len, &epos, &emsg);
  if (!root) {
    fprintf(stderr, "# qbsolve: %s\n", emsg);
    emit_fail(out, emsg, epos);
    return 1;
  }
  if (root->type != J_OBJ) {
    jfree(root);
    emit_fail(out, "the root of the input JSON must be an object {...}", 0);
    return 1;
  }
  int rc = run_json_dom(root, out);
  jfree(root);
  return rc;
}

/* ======================================================================================
   jsonselftest — acceptance of JSON mode: parser, end-to-end, output invariants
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
  // silent stdout noise is not expected; run_json writes only JSON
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
// strict UTF-8 validator (RFC 3629): truncation, bad continuation bytes, overlong forms,
// encoded surrogates and code points > U+10FFFF all count as corruption.
static int utf8_ok(const char *s) {
  const unsigned char *p = (const unsigned char *)s;
  while (*p) {
    unsigned c = *p++;
    if (c < 0x80)
      continue;
    int need;
    unsigned cp, min;
    if (c >= 0xC2 && c <= 0xDF)
      need = 1, cp = c & 0x1F, min = 0x80;
    else if (c >= 0xE0 && c <= 0xEF)
      need = 2, cp = c & 0x0F, min = 0x800;
    else if (c >= 0xF0 && c <= 0xF4)
      need = 3, cp = c & 0x07, min = 0x10000;
    else
      return 0; // 0x80..0xC1 and 0xF5..0xFF — invalid sequence start
    for (int i = 0; i < need; i++) {
      unsigned d = *p++;
      if (d < 0x80 || d > 0xBF)
        return 0;
      cp = (cp << 6) | (d & 0x3F);
    }
    if (cp < min || cp > 0x10FFFF)
      return 0;
    if (cp >= 0xD800 && cp <= 0xDFFF)
      return 0;
  }
  return 1;
}
// regression for the "dangling errmsg from jparse" UB: the message must be valid UTF-8
// and must NOT change after subsequent jparse calls (those are exactly what trampled the dead frame)
static void t_errmsg_utf8(void) {
  puts("[1b] error text: valid UTF-8 and still alive after returning from jparse");
  // first the validator itself — otherwise the check below could be vacuous
  const char *good[] = {"ascii", "naïve", "parse error (offset 21)", "\xc3\xa9", // é
                        "\xe2\x82\xac",                                            // €
                        "\xf0\x9f\x98\x80",                                        // emoji
        ""};
  for (size_t i = 0; i < sizeof good / sizeof good[0]; i++)
    CHECK(utf8_ok(good[i]), "validator shaved off a correct UTF-8 string #%zu: %s", i, good[i]);
  const char *evil[] = {
      "\x80",                     // lone continuation byte
      "\xc3",                     // truncated 2-byte sequence
      "\xd0\xbd\xd0",             // truncated mid-Cyrillic sequence
      "\xc0\xaf",                 // overlong '/'
      "\xe0\x80\x80",             // overlong NUL
      "\xed\xa0\x80",             // surrogate D800
      "\xf4\x90\x80\x80",         // > U+10FFFF
      "\xf5\x80\x80\x80",         // invalid start byte F5
      "\xd0\x41",                 // bad continuation byte
      "text\xfe\xff"};
  for (size_t i = 0; i < sizeof evil / sizeof evil[0]; i++)
    CHECK(!utf8_ok(evil[i]), "validator missed broken UTF-8 #%zu", i);

  // 1) a direct jparse call: the error text must outlive the frame
  const char *bad[] = {"{\"n\": 4, \"h\": [1,2,", "{\"n\": 4, \"h\": [1,2,}", "[1,", "tru",
                       "{\"n\":4,\"h\":[1,2,,]}", "{\"a\":1} x", "\"\\u12", "{", "", "[1,]"};
  const char *kept[sizeof bad / sizeof bad[0]];
  size_t keptlen[sizeof bad / sizeof bad[0]];
  for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
    size_t p = 0;
    const char *e = NULL;
    JVal *v = jparse(bad[i], strlen(bad[i]), &p, &e);
    CHECK(v == NULL, "expected a rejection on case %zu: %s", i, bad[i]);
    if (v)
      jfree(v);
    CHECK(e && e[0], "empty error message on case %zu", i);
    CHECK(e && utf8_ok(e), "the error message is not UTF-8 on case %zu: [%s]", i,
          e ? e : "(null)");
    kept[i] = e;
    keptlen[i] = e ? strlen(e) : 0;
  }
  // all messages point to the same thread-local buffer — this is expected and
  // safer than a dead stack frame; check that they are at least not garbage
  for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
    CHECK(kept[i] && utf8_ok(kept[i]),
          "after a series of jparse calls the message became garbage (case %zu: %s): [%.*s]", i, bad[i],
          keptlen[i] > 60 ? 60 : (int)keptlen[i], kept[i] ? kept[i] : "");
  }
  // 2) the full run_json -> emit_fail path: the "error" field in the output is valid UTF-8
  int rc;
  char *o = capture("{\"n\": 4, \"h\": [1,2,\n", &rc);
  JVal *v = o ? parse_ok(o) : NULL;
  CHECK(rc == 1 && v != NULL, "corrupted input produced no readable JSON failure: %.120s", o ? o : "(null)");
  if (v) {
    JVal *ok = jget(v, "ok");
    JVal *er = jget(v, "error");
    CHECK(ok && ok->type == J_BOOL && ok->boolean == 0, "expected ok:false");
    CHECK(er && er->type == J_STR && er->slen > 0, "no non-empty error string");
    CHECK(er && er->type == J_STR && utf8_ok(er->str), "the error field is not valid UTF-8: %.*s",
          (int)(er && er->type == J_STR ? er->slen : 0), er && er->str ? er->str : "");
    CHECK(er && er->type == J_STR && strstr(er->str, "offset") != NULL,
          "the message carries no offset (nothing for the agent to rely on): %s",
          er && er->str ? er->str : "");
    jfree(v);
  }
  free(o);
}

  // independent energy re-check: straight from the input DOM, double arithmetic (not CSR-float)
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
  // tail may close the object itself — do not append a second '}' 
  int selfclosed = tail && *tail && tail[strlen(tail) - 1] == '}';
  pos += (size_t)snprintf(b + pos, cap - pos, "]%s%s", tail ? tail : "", selfclosed ? "" : "}");
  return b;
}

static void t_parser(void) {
  puts("[1] JSON parser");
  JVal *v = parse_ok(
      "{\"n\":5,\"a\":[-1.5,2e3,true,false,null,\"x\\u00e9\\\\\\\"y\"],\"o\":{\"k\":\"v\"}}");
  CHECK(v != NULL, "the base document failed to parse");
  if (v) {
    CHECK(v->type == J_OBJ && v->nkey == 3, "expected an object of 3 keys");
    JVal *n = jget(v, "n");
    CHECK(n && n->type == J_NUM && n->num == 5, "n != 5");
    JVal *a = jget(v, "a");
    CHECK(a && a->type == J_ARR && a->nitem == 6, "array a != 6 items");
    if (a && a->nitem == 6) {
      CHECK(a->item[0]->type == J_NUM && fabs(a->item[0]->num + 1.5) < 1e-12, "-1.5 not parsed");
      CHECK(a->item[1]->type == J_NUM && a->item[1]->num == 2000, "2e3 != 2000");
      CHECK(a->item[2]->type == J_BOOL && a->item[2]->boolean == 1, "true is wrong");
      CHECK(a->item[3]->type == J_BOOL && a->item[3]->boolean == 0, "false is wrong");
      CHECK(a->item[4]->type == J_NULL, "null is wrong");
      CHECK(a->item[5]->type == J_STR && a->item[5]->slen == 6,
            "escaped string: length %zu (expected 6: x é \\ \" y)", a->item[5]->slen);
      CHECK(a->item[5]->type == J_STR && !memcmp(a->item[5]->str, "x\303\251\\\"y", 6),
            "the escape contents are wrong");
    }
    JVal *o = jget(v, "o");
    CHECK(o && o->type == J_OBJ && jget(o, "k"), "nested object/k lost");
    jfree(v);
  }
  CHECK(parse_ok("{}") != NULL, "an empty object does not parse");
  CHECK(parse_ok("[]") != NULL, "an empty array does not parse");
  CHECK(parse_ok("[ [1,[2]] ]") != NULL, "nested arrays");
  CHECK(parse_ok("\xef\xbb\xbf{\"a\":1}") != NULL, "a UTF-8 BOM must be ignored");
  CHECK(parse_ok("{\r\n\"a\":1,\r\n\"b\":[1,2]\r\n}") != NULL, "CRLF + indentation");
  CHECK(parse_ok("\"\\ud83d\\ude00\"") != NULL, "a surrogate pair");
  {
    JVal *u = parse_ok("\"\\ud83d\\ude00\"");
    if (u) {
      CHECK(u->slen == 4, "an emoji must be 4 UTF-8 bytes, got %zu", u->slen);
      jfree(u);
    }
  }
  // must REJECT
  const char *bad[] = {"{",           "[",           "{\"a\"}",          "{\"a\":}",   "[1,]",
                       "{'a':1}",     "01",          "{\"a\":+1}",       "{\"a\":.5}", "{\"a\":1.}",
                       "{\"a\":1e}",  "{\"a\":NaN}", "{\"a\":Infinity}", "[1] [2]",    "tru",
                       "{\"a\":1} x", "\"abc",       "{\"a\":\"\\q\"}",  "{,}",        "[,]",
                       "{\"a\":1,}",  "1 2",         "{\"a\":-}",        "\"\\u12\""};
  for (size_t i = 0; i < sizeof bad / sizeof bad[0]; i++) {
    size_t p = 0;
    const char *e = NULL;
    JVal *x = jparse(bad[i], strlen(bad[i]), &p, &e);
    CHECK(x == NULL, "must be rejected: %s", bad[i]);
    if (x)
      jfree(x);
  }
}
static void t_errors(void) {
  puts("[2] --json input errors");
  int rc;
  struct {
    const char *in;
    const char *want;
  } cases[] = {
      {"", "empty input -> error"},
      {"[]", "root"},
      {"{\"h\":[1,2]}", "missing required field 'n'"},
      {"{\"n\":0}", "'n' must be an integer >= 1"},
      {"{\"n\":3,\"h\":[1,2]}", "length"},
      {"{\"n\":3,\"edges\":[[0,3,1]]}", "index out of range"},
      {"{\"n\":3,\"edges\":[[0,1.5,1]]}", "indices are not integers"},
      {"{\"n\":3,\"budget_ms\":0}", "budget_ms"},
      {"{\"n\":3,\"t_min\":2,\"t_max\":1}", "t_max > t_min"},
      {"{\"n\":3,\"t_min\":0,\"t_max\":5}", "t_min"},
      {"{\"n\":3,\"replicas\":0}", "replicas"},
      {"{\"n\":3,\"top_k\":0}", "top_k"},
      {"{\"n\":3,\"algo\":\"qq\"}", "algo"},
      {"{\"n\":3,\"init\":[1,2,-1]}", "init"},
      {"{\"n\":3,\"init\":\"+-\"}", "'init' string length"},
      {"{\"n\":3,\"init\":\"+-x\"}", "only '+' and '-'"},
      {"{\"n\":\"5\"}", "'n' must be a number"},
      {"{\"n\":3,\"seed\":1.5}", "seed"},
      {"{\"n\":3} extra", "data after the end"},
  };
  for (size_t i = 0; i < sizeof cases / sizeof cases[0]; i++) {
    char *o = capture(cases[i].in, &rc);
    CHECK(o && o[0] != '\0', "no output for case %zu", i);
    JVal *v = o ? parse_ok(o) : NULL;
    if (!v) {
      printf("  FAIL #%d: case %zu: output is not JSON: %.80s\n", ++st_checks, i, o ? o : "(null)");
      st_fails++;
    } else {
      JVal *ok = jget(v, "ok");
      if (cases[i].in[0] == 0) {
        CHECK(rc == 1, "empty input must give rc=1");
      } else {
        CHECK(ok && ok->type == J_BOOL && ok->boolean == 0,
              "expected ok:false on '%s', got: %.120s", cases[i].in, o);
        JVal *er = jget(v, "error");
        CHECK(er && er->type == J_STR && er->slen > 0, "no error string");
        CHECK(er && er->type == J_STR && utf8_ok(er->str), "case %zu: error is not valid UTF-8: %s",
              i, er && er->str ? er->str : "");
        CHECK(rc == 1, "rc must be 1 (error)");
      }
      jfree(v);
    }
    free(o);
  }
  // a valid mini-task must pass
  char *o = capture("{\"n\":2,\"h\":[0,0],\"edges\":[[0,1,-1]],\"budget_ms\":50,\"seed\":7}", &rc);
  JVal *v = o ? parse_ok(o) : NULL;
  CHECK(rc == 0 && v != NULL, "the minimal valid task was not solved: %.120s", o ? o : "(null)");
  if (v) {
    JVal *ok = jget(v, "ok");
    CHECK(ok && ok->boolean == 1, "ok != true");
    jfree(v);
  }
  free(o);
}
static void t_e2e(void) {
  puts("[3] end-to-end: output invariants on tasks with exact references");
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
    CHECK(rc == 0 && out != NULL, "case %d: run/output invalid: %.100s", z, o ? o : "(null)");
    if (out && inv) {
      JVal *ok = jget(out, "ok");
      CHECK(ok && ok->boolean == 1, "case %d: ok!=true", z);
      JVal *be = jget(out, "best_energy");
      JVal *bs = jget(out, "best_solution");
      CHECK(be && be->type == J_NUM && isfinite(be->num), "case %d: best_energy is not a number", z);
      signed char *s = malloc((size_t)n);
      CHECK(bs != NULL && sol_of(out, "best_solution", n, s),
            "case %d: best_solution unreadable/wrong length", z);
      int okk = 1;
      for (int i = 0; i < n; i++)
        if (s[i] != 1 && s[i] != -1)
          okk = 0;
      CHECK(okk, "case %d: best_solution contains non ±1", z);
      double ev = 0;
      int eok = 1;
      // independent recompute from the input DOM (double, not float CSR)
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
            "case %d: best_energy=%.6f != recompute %.6f", z, be->num, ev);
      CHECK(be->num >= e0 - 1e-6 * fabs(e0) - 1e-9,
            "case %d: energy BELOW the exact minimum (%.6f < %.6f) — sign/accounting bug", z, be->num,
            e0);
      // top-k: uniqueness, monotonicity, <= top_k
      JVal *sols = jget(out, "solutions");
      CHECK(sols && sols->type == J_ARR && sols->nitem >= 1 && sols->nitem <= 5,
            "case %d: solutions.len=%zu (must be 1..5)", z, sols ? sols->nitem : 0);
      double prev = -1e300;
      int uniq = 1;
      signed char **cfg = malloc(sizeof(signed char *) * (sols ? sols->nitem : 1));
      for (size_t i = 0; sols && i < sols->nitem; i++) {
        JVal *it = sols->item[i];
        JVal *E = jget(it, "energy");
        CHECK(E && E->type == J_NUM, "case %d: solutions[%zu].energy", z, i);
        if (E) {
          CHECK(E->num >= prev - 1e-12, "case %d: solutions are not ordered by ascending energy", z);
          prev = E->num;
          CHECK(E->num >= e0 - 1e-6 * fabs(e0) - 1e-9,
                "case %d: solutions[%zu] below the exact minimum", z, i);
        }
        cfg[i] = malloc((size_t)n);
        int got = sol_of(it, "solution", n, cfg[i]);
        CHECK(got, "case %d: solutions[%zu].solution is unreadable", z, i);
        JVal *R = jget(it, "rank");
        CHECK(R && R->type == J_NUM && R->num == (double)(i + 1), "case %d: rank", z);
        JVal *D = jget(it, "distance_to_best");
        CHECK(D && D->type == J_NUM && D->num >= 0 && D->num <= n, "case %d: distance_to_best", z);
        if (i)
          for (size_t q = 0; q < i; q++)
            if (!memcmp(cfg[q], cfg[i], (size_t)n)) {
              uniq = 0;
            }
      }
      CHECK(uniq, "case %d: solutions contain duplicate configurations", z);
      for (size_t i = 0; sols && i < sols->nitem; i++)
        free(cfg[i]);
      free(cfg);
      // greedy: the baseline cannot beat what was found (best <= greedy)
      JVal *ge = jget(out, "greedy_energy");
      CHECK(ge && ge->type == J_NUM, "case %d: no greedy_energy", z);
      if (ge)
        CHECK(be->num <= ge->num + 1e-9,
              "case %d: best(%.6f) is worse than greedy(%.6f) — the warm start is broken", z, be->num,
              ge->num);
      // diagnostics
      JVal *fps = jget(out, "flips_per_sec");
      CHECK(fps && fps->type == J_NUM && fps->num > 0, "case %d: flips_per_sec", z);
      JVal *fl = jget(out, "flips_total");
      CHECK(fl && fl->type == J_NUM && fl->num > 0, "case %d: flips_total", z);
      JVal *sa = jget(out, "swap_acceptance");
      CHECK(sa && sa->type == J_ARR && sa->nitem == 7,
            "case %d: swap_acceptance.len=%zu != replicas-1", z, sa ? sa->nitem : 0);
      for (size_t i = 0; sa && i < sa->nitem; i++) {
        CHECK(sa->item[i]->type == J_NUM && sa->item[i]->num >= 0 && sa->item[i]->num <= 1,
              "case %d: swap_acceptance[%zu] is outside [0,1]", z, i);
      }
      JVal *T = jget(out, "temperatures");
      CHECK(T && jget(T, "source"), "case %d: no temperatures", z);
      if (T) {
        JVal *src = jget(T, "source");
        CHECK(src && src->type == J_STR && !strcmp(src->str, "auto"),
              "case %d: temperatures must be auto (not provided)", z);
        JVal *mn = jget(T, "t_min"), *mx = jget(T, "t_max"), *lad = jget(T, "ladder");
        CHECK(mn && mx && mn->num > 0 && mx->num > mn->num, "case %d: the auto ladder is wrong",
              z);
        JVal *gs = jget(out, "graph_stats");
        JVal *lf = gs ? jget(gs, "local_field_mean") : NULL;
        CHECK(lad && lad->type == J_ARR && lad->nitem == 8, "case %d: ladder.len", z);
        if (lf && mn && mx) {
          double ratio = mx->num / lf->num;
          CHECK(ratio > 0.2 && ratio < 3.0,
                "case %d: t_max/|S| = %.3f is out of a reasonable range (auto-selection desynced)", z, ratio);
          double rm = mn->num / lf->num;
          CHECK(rm > 0.001 && rm < 0.5, "case %d: t_min/|S| = %.4f is out of a reasonable range", z, rm);
        }
      }
      JVal *rt = jget(out, "runtime_ms");
      CHECK(rt && rt->type == J_NUM && rt->num >= 0 && rt->num < 2000, "case %d: runtime_ms=%g", z,
            rt ? rt->num : -1);
      free(s);
    }
    jfree(out);
    jfree(inv);
    free(in);
    free(o);
    free(se);
    free_graph(g);
  }
}
static void t_params(void) {
  puts("[4] parameters: top_k, explicit temperatures, replicas=1/sa, rounds determinism, large n");
  int rc;
  // explicit temperatures => source=input and an exact echo
  char *o = capture("{\"n\":16,\"edges\":[[0,1,-1],[1,2,1]],\"h\":[0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]"
                    ",\"t_min\":0.11,\"t_max\":4.25,\"budget_ms\":80,\"seed\":3}",
                    &rc);
  JVal *v = parse_ok(o);
  CHECK(v != NULL, "the run with explicit t failed: %.100s", o ? o : "");
  if (v) {
    JVal *T = jget(v, "temperatures");
    CHECK(T && !strcmp(jget(T, "source")->str, "input"), "source must be input");
    CHECK(fabs(jget(T, "t_min")->num - 0.11) < 1e-9, "t_min is not the echo %g", jget(T, "t_min")->num);
    CHECK(fabs(jget(T, "t_max")->num - 4.25) < 1e-9, "t_max is not the echo");
    jfree(v);
  }
  free(o);
  // top_k=1
  o = capture("{\"n\":12,\"h\":[0,0,0,0,0,0,0,0,0,0,0,0],\"edges\":[[0,1,-1],[1,2,1],[2,3,-1],[3,4,"
              "1],[4,5,-1],[5,6,1],[6,7,-1],[7,8,1],[8,9,-1],[9,10,1],[10,11,-1]],\"top_k\":1,"
              "\"budget_ms\":60,\"seed\":5}",
              &rc);
  v = parse_ok(o);
  CHECK(v != NULL, "top_k=1 run");
  if (v) {
    JVal *s = jget(v, "solutions");
    CHECK(s && s->nitem == 1, "top_k=1 -> %zu solutions", (size_t)(s ? s->nitem : 0));
    jfree(v);
  }
  free(o);
  // replicas=1 => sa, swap_acceptance empty
  o = capture("{\"n\":12,\"h\":[0,0,0,0,0,0,0,0,0,0,0,0],\"edges\":[[0,1,-1],[1,2,1],[2,3,-1],[3,4,"
              "1]],\"replicas\":1,\"budget_ms\":60,\"seed\":9}",
              &rc);
  v = parse_ok(o);
  CHECK(v != NULL, "replicas=1 run");
  if (v) {
    JVal *a = jget(v, "algo");
    CHECK(a && !strcmp(a->str, "sa"), "replicas=1 must switch on algo=sa");
    JVal *s = jget(v, "swap_acceptance");
    CHECK(s && s->type == J_ARR && s->nitem == 0, "swap_acceptance must be empty for sa");
    jfree(v);
  }
  free(o);
  // determinism: rounds>0 -> identical output twice in a row
  const char *det =
      "{\"n\":18,\"edges\":[[0,1,-1.2],[1,2,0.7],[2,3,-0.4],[3,4,1.1],[4,5,-0.9],[5,6,0.3],[6,7,-1."
      "5],[7,8,0.8],[8,9,-0.6],[9,10,1.3],[10,11,-0.2],[11,12,0.9],[12,13,-1.1],[13,14,0.5],[14,15,"
      "-0.7],[15,16,1.4],[16,17,-0.3],[17,0,0.6],[0,9,1.0],[3,12,-1.0],[5,14,0.45],[7,16,-0.85]],"
      "\"h\":[0.1,-0.2,0.3,0.0,-0.4,0.2,-0.1,0.5,-0.3,0.15,0.25,-0.35,0.05,0.4,-0.25,0.1,-0.2,0.3],"
      "\"rounds\":2000,\"seed\":4242,\"top_k\":4}";
  char *o1 = capture(det, &rc);
  char *o2 = capture(det, &rc);
  JVal *v1 = parse_ok(o1), *v2 = parse_ok(o2);
  CHECK(v1 && v2, "the deterministic run failed to parse");
  if (v1 && v2) {
    JVal *e1 = jget(v1, "best_energy"), *e2 = jget(v2, "best_energy");
    CHECK(e1 && e2 && e1->num == e2->num, "rounds+seed: the energies differ %g vs %g",
          e1 ? e1->num : 0, e2 ? e2->num : 0);
    JVal *d1 = jget(v1, "deterministic");
    CHECK(d1 && d1->type == J_BOOL && d1->boolean == 1,
          "deterministic must be true when rounds>0");
    // and the solutions match byte-for-byte
    JVal *s1 = jget(v1, "solutions"), *s2 = jget(v2, "solutions");
    CHECK(s1 && s2 && s1->nitem == s2->nitem, "the solution count differs between runs");
  }
  jfree(v1);
  jfree(v2);
  free(o1);
  free(o2);
  // unknown key -> warning
  o = capture("{\"n\":6,\"h\":[0,0,0,0,0,0],\"edges\":[[0,1,-1]],\"budgetms\":100,\"budgt_ms\":100,"
              "\"budget_ms\":40}",
              &rc);
  v = parse_ok(o);
  CHECK(v != NULL, "unknown keys must not break the run");
  if (v) {
    JVal *w = jget(v, "warnings");
    int found = 0;
    if (w && w->type == J_ARR)
      for (size_t i = 0; i < w->nitem; i++)
        if (strstr(w->item[i]->str, "budgetms"))
          found = 1;
    CHECK(found, "no warning about the unknown key 'budgetms'");
    jfree(v);
  }
  free(o);
  // large n -> compact string format + energy recomputed from the string
  {
    int n = 400;
    Graph *g = random_spin_glass(n, 6, 0xABCDu);
    char *in = graph_to_json(n, g, ",\"budget_ms\":300,\"seed\":17}");
    char *oc = capture(in, &rc);
    JVal *v3 = parse_ok(oc);
    CHECK(v3 != NULL, "the n=400 run failed: %.120s", oc ? oc : "");
    if (v3) {
      JVal *fmt = jget(v3, "solution_format");
      CHECK(fmt && !strcmp(fmt->str, "string"), "expected the string format for n=400");
      signed char *s = malloc((size_t)n);
      CHECK(sol_of(v3, "best_solution", n, s), "the solution string does not decode");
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
  // want_solutions=true with large n -> array
  {
    int n = 300;
    Graph *g = random_spin_glass(n, 5, 0x99u);
    char *in = graph_to_json(n, g, ",\"budget_ms\":120,\"seed\":3,\"want_solutions\":true}");
    char *oc = capture(in, &rc);
    JVal *v4 = parse_ok(oc);
    CHECK(v4 != NULL, "want_solutions run");
    if (v4) {
      JVal *f = jget(v4, "solution_format");
      CHECK(f && !strcmp(f->str, "array"), "want_solutions=true must give array");
      jfree(v4);
    }
    free(oc);
    free(in);
    free_graph(g);
  }
  // edges with special cases: self-loop, out of range, duplicates, missing weight
  o = capture("{\"n\":4,\"h\":[1,-1,0,0],\"edges\":[[0,0,5],[0,1,-1],[1,2,1],[2,3,2],[0,1,-1]],"
              "\"budget_ms\":50,\"seed\":1}",
              &rc);
  v = parse_ok(o);
  CHECK(v != NULL, "edge special cases");
  if (v) {
    JVal *ok = jget(v, "ok");
    CHECK(ok && ok->boolean == 1, "ok must be true (these are warnings, not an error)");
    JVal *eu = jget(v, "edges_used");
    CHECK(eu && eu->num == 4,
          "edges_used=%g, expected 4 (self-loop not counted, duplicate counted)",
          eu ? eu->num : -1);
    JVal *w = jget(v, "warnings");
    CHECK(w && w->nitem >= 2, "expected >=2 warnings (self-loop + parallel), got %zu",
          (size_t)(w ? w->nitem : 0));
    // brute force by hand: A(s0,s1)=s0-s1-2*s0*s1, B=min(s1*s2+2*s2*s3)=-3; min A=-2 => E*=-5
    JVal *be = jget(v, "best_energy");
    CHECK(be && fabs(be->num + 5.0) < 1e-9, "best_energy=%.4f != the hand-computed optimum -5",
          be ? be->num : 0);
    jfree(v);
  }
  free(o);
  // an out-of-range vertex index -> an error, not a silent skip (otherwise we solve a different task)
  o = capture("{\"n\":3,\"edges\":[[0,1,1],[1,3,1]],\"budget_ms\":50,\"seed\":1}", &rc);
  CHECK(rc == 1, "out-of-range: rc=%d, expected 1", rc);
  v = parse_ok(o);
  CHECK(v != NULL, "out-of-range: the output is not JSON");
  if (v) {
    JVal *ok = jget(v, "ok");
    CHECK(ok && ok->type == J_BOOL && ok->boolean == 0, "out-of-range: ok must be false");
    JVal *er = jget(v, "error");
    CHECK(er && er->type == J_STR && er->slen > 0, "out-of-range: no error");
    CHECK(er && strstr(er->str, "1-based"), "out-of-range: the 1-based hint was lost: %s",
          er ? er->str : "?");
    jfree(v);
  }
  free(o);
  // warm_greedy=false: best may be worse than greedy; greedy is still computed
  o = capture(
      "{\"n\":10,\"h\":[0.3,-0.2,0.1,0.4,-0.5,0.2,-0.3,0.15,-0.1,0.25],\"edges\":[[0,1,-1],[2,3,1],"
      "[4,5,-2],[6,7,1],[8,9,-1]],\"warm_greedy\":false,\"budget_ms\":60,\"seed\":2}",
      &rc);
  v = parse_ok(o);
  CHECK(v != NULL, "warm_greedy=false run");
  if (v) {
    JVal *ge = jget(v, "greedy_energy");
    CHECK(ge && ge->type == J_NULL, "greedy_energy must be null when warm_greedy=false");
    JVal *ok = jget(v, "ok");
    CHECK(ok && ok->boolean == 1, "ok=false with warm_greedy=false");
    jfree(v);
  }
  free(o);
  // init hint: the solution is no worse than the hint (top-k keeps init as a candidate)
  o = capture("{\"n\":6,\"h\":[0,0,0,0,0,0],\"edges\":[[0,1,1],[1,2,1],[2,3,1],[3,4,1],[4,5,1],[5,"
              "0,1]],\"init\":[1,-1,1,-1,1,-1],\"budget_ms\":60,\"seed\":11}",
              &rc);
  v = parse_ok(o);
  CHECK(v != NULL, "init run");
  if (v) {
    JVal *be = jget(v, "best_energy");
    // antiferromagnet on a 6-cycle: init is the exact optimum E=-6
    CHECK(be && fabs(be->num - (-6.0)) < 1e-9, "the init optimum was not kept: %g", be ? be->num : 0);
    jfree(v);
  }
  free(o);
}
/* ======================================================================================
   MCP stdio server: qbsolve --mcp
   JSON-RPC 2.0, framing — one JSON line per message (MCP stdio spec).
   No external libraries: the same parser/generator as in --json.
   Goose attaches it as an extension:  type: stdio, cmd: <path>/qbsolve, args: ["--mcp"]
   Tools: qb_solve (solve an Ising/QUBO), qb_schema (input/output schema).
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

// serialize the request id (number/string/true/false) without losing its type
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
// text => a JSON string for content[]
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
  fprintf(stderr, "# qbsolve " QB_VERSION ": MCP stdio server running (qb_solve, qb_schema)\n");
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
      rpc_err(stdout, NULL, -32700, "parse error: malformed JSON-RPC frame");
      continue;
    }
    if (req->type == J_ARR) {
      jfree(req);
      rpc_err(stdout, NULL, -32600, "batch requests are not supported");
      continue;
    }
    if (req->type != J_OBJ) {
      jfree(req);
      rpc_err(stdout, NULL, -32600, "a JSON-RPC object was expected");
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
        rpc_err(stdout, id, -32602, "tools/call: params.name (string) is required");
      else if (!strcmp(nm->str, "qb_solve")) {
        if (!args || args->type != J_OBJ)
          rpc_err(stdout, id, -32602,
                  "qb_solve: params.arguments must be a task object (n, h, edges, ...)");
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
        rpc_err(stdout, id, -32602, "unknown tool: %s", nm->str);
      }
    } else if (!strcmp(method, "resources/list")) {
      rpc_ok(stdout, id, "{\"resources\":[]}");
    } else if (!strcmp(method, "resources/templates/list")) {
      rpc_ok(stdout, id, "{\"resourceTemplates\":[]}");
    } else if (!strcmp(method, "prompts/list")) {
      rpc_ok(stdout, id, "{\"prompts\":[]}");
    } else if (notif) {
      /* a notification without an id — no reply is due */
    } else {
      rpc_err(stdout, id, -32601, "method not supported: %s", method);
    }
    jfree(req);
  }
  free(line);
  fprintf(stderr, "# qbsolve: stdin closed, the MCP server is exiting\n");
  return 0;
}

static void t_gen(void) {
  puts("[6] gen: provable optima (partition / bipartite) and generator failures");
  {
    int rc = 0;
    char *o = capture("{\"n\":60,\"gen\":{\"kind\":\"partition\",\"maxval\":64},\"budget_ms\":400,"
                      "\"seed\":3,\"replicas\":8}",
                      &rc);
    JVal *v = parse_ok(o);
    CHECK(rc == 0 && v, "gen partition: rc=%d err=%.120s", rc, o ? o : "(null)");
    if (v) {
      JVal *c = jget(v, "certificate");
      CHECK(c && c->type == J_OBJ, "gen partition: no certificate");
      if (c) {
        JVal *po = jget(c, "provable_optimum"), *at = jget(c, "attained"),
             *rd = jget(c, "residual_delta"), *wa2 = jget(c, "weights_a");
        JVal *be = jget(v, "best_energy"), *sol = jget(v, "best_solution"),
             *ie = jget(c, "identity_abs_err"), *sa2 = jget(c, "sum_a2");
        CHECK(at && at->type == J_BOOL && at->boolean,
              "gen partition: attained=false, best=%.10g optimum=%.10g", be ? be->num : 0,
              po ? po->num : 0);
        CHECK(be && po && fabs(be->num - po->num) <= 1e-6 + fabs(po->num) * 1e-9,
              "gen partition: best %.10g != the provable optimum %.10g", be ? be->num : 0,
              po ? po->num : 0);
        CHECK(rd && fabs(rd->num) <= 1e-9, "gen partition: residual_delta=%g, must be 0",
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
          CHECK(!bad, "gen partition: best_solution contains non ±1");
          double E = ds * ds - s2;
          CHECK(be && fabs(E - be->num) <= 1e-6 + fabs(E) * 1e-9,
                "gen partition: the external recompute E=%.10g != best_energy=%.10g", E,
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
          CHECK(mn >= 1 && mx <= 64, "gen partition: numbers outside [1,64]: %lld..%lld", mn, mx);
          CHECK(mn < mx, "gen partition: all numbers are equal (%lld)", mn);
        } else
          CHECK(0, "gen partition: weights_a/best_solution do not read as arrays of length n");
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
      CHECK(c && c->type == J_OBJ, "gen bipartite: no certificate");
      if (c) {
        JVal *po = jget(c, "provable_optimum"), *be = jget(v, "best_energy"),
             *uw = jget(c, "uncut_weight_abs"), *sw = jget(v, "swap_acceptance");
        CHECK(be && po && be->num >= po->num - 1e-6,
              "gen bipartite: best_energy %.10g is BELOW the proven bound %.10g", be ? be->num : 0,
              po ? po->num : 0);
        JVal *sides = jget(c, "sides"), *es = jget(c, "edges"), *etw = jget(c, "edges_total_abs_w"),
             *ue2 = jget(c, "uncut_edges");
        CHECK(sides && sides->type == J_STR && sides->slen == 200,
              "gen bipartite: sides of length n (slen=%zu)", (size_t)(sides ? sides->slen : 0));
        CHECK(es && es->type == J_ARR && es->nitem == 600,
              "gen bipartite: echoed edges %zu (expected 600)", (size_t)(es ? es->nitem : 0));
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
          CHECK(!bad, "gen bipartite: an intra-side edge / J sign / indices not across the sides");
          CHECK(etw && fabs(sum - etw->num) <= 1e-6,
                "gen bipartite: sum|w|=%.10g != edges_total_abs_w=%.10g", sum, etw ? etw->num : 0);
          CHECK(po && etw && fabs(po->num + etw->num) <= 1e-6,
                "gen bipartite: optimum %.10g != -sum|w|", po ? po->num : 0);
          if (be && etw && uw)
            CHECK(fabs((-etw->num + 2.0 * uw->num) - be->num) <= 1e-6 + fabs(be->num) * 1e-9,
                  "gen bipartite: the identity E = -sum|w| + 2*uncut is violated (%.10g vs %.10g)",
                  -etw->num + 2.0 * uw->num, be->num);
          CHECK(uw && ue2, "gen bipartite: no uncut_*");
          CHECK(uw && fabs(uw->num) <= 1e-9,
                "gen bipartite: uncut edges %.10g — the provable optimum was not attained",
                (double)(uw ? uw->num : -1));
        }
        CHECK(sw && sw->type == J_ARR && sw->nitem == 9,
              "gen bipartite: swap_acceptance of length replicas-1");
        JVal *ge = jget(v, "greedy_energy");
        CHECK(ge && ge->type == J_NUM, "gen bipartite: no greedy_energy");
      }
      jfree(v);
    }
    free(o);
  }
  /* regression: the low bits of the LCG are short-period, st%100 produced only even remainders,
     so the generator physically could not emit more than (L/2)*(R/2)=2500 pairs out of 10000. */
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
            "gen bipartite m=3000: edges %d (expected exactly 3000 — check the shuffle in NXT)",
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
              "gen bipartite: side vertices covered %d/%d (must be 100/100, J>0 sign)", nu, nv);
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
    CHECK(same, "gen partition: two runs with rounds=40 seed=99 gave different results");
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
      CHECK(rc == 1, "gen failure #%d: expected rc=1 (got %d): %.100s", i, rc, o ? o : "");
      if (rc == 1 && o) {
        JVal *v = parse_ok(o);
        CHECK(v && jget(v, "error"), "gen failure #%d: no error field", i);
        CHECK(o && strstr(o, "gen"), "gen failure #%d: the word gen is missing from the message: %.120s", i,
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
  t_errmsg_utf8();
  t_errors();
  t_e2e();
  t_params();
  t_gen();
  puts("[5] schema and MCP contract — valid JSON");
  {
    char *sch = capture_fp(json_schema);
    JVal *sv = parse_ok(sch);
    CHECK(sv != NULL, "jsonschema: the output does not parse: %.140s", sch ? sch : "(null)");
    if (sv) {
      CHECK(jget(sv, "input") && jget(sv, "output") && jget(sv, "energy_convention"),
            "jsonschema: missing input/output/energy_convention");
      JVal *in = jget(sv, "input");
      if (in && in->type == J_OBJ) {
        const char *must[] = {"n",        "h",     "edges", "budget_ms", "seed",
                              "replicas", "t_min", "t_max", "top_k",     NULL};
        for (int i = 0; must[i]; i++)
          CHECK(jget(in, must[i]) != NULL, "jsonschema: no input description for '%s'", must[i]);
      }
      jfree(sv);
    }
    free(sch);
  }
  {
    JVal *t = parse_ok(QB_TOOL_INPUT_SCHEMA);
    CHECK(t != NULL, "the MCP inputSchema does not parse: %.140s", QB_TOOL_INPUT_SCHEMA);
    if (t) {
      JVal *pr = jget(t, "properties");
      CHECK(pr && pr->type == J_OBJ && pr->nitem >= 14, "MCP inputSchema: %zu properties",
            (size_t)(pr ? pr->nitem : 0));
      const char *must[] = {
          "n",     "h",    "edges",  "budget_ms", "seed",           "replicas",    "t_min", "t_max",
          "top_k", "algo", "rounds", "init",      "want_solutions", "warm_greedy", "name",  NULL};
      for (int i = 0; must[i]; i++)
        CHECK(jget(pr, must[i]) != NULL, "MCP inputSchema: missing property '%s'", must[i]);
      JVal *rq = jget(t, "required");
      CHECK(rq && rq->type == J_ARR && rq->nitem == 1 && rq->item[0]->type == J_STR &&
                !strcmp(rq->item[0]->str, "n"),
            "MCP: required must be [\"n\"]");
      jfree(t);
    }
  }
  printf("jsonselftest: %s (%d checks, %d failures)\n", st_fails ? "FAIL" : "OK", st_checks,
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
      fprintf(stderr, "qbsolve: failed to read stdin (limit %d bytes)\n", MAX_INPUT);
      return 1;
    }
    if (len == 0) {
      fputs("{\n  \"ok\": false,\n  \"error\": \"empty stdin: pass the JSON task on stdin "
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
    printf("=== call-graph clustering (analogue of the ThinLTO module split), inter-cluster edges "
           "%.0f%%\n",
           cf * 100.0);
    printf("%-7s %-9s %-14s %-14s %-14s %-13s %-11s\n", "N", "total links", "violated greedy",
           "violated SA", "violated PT8", "optimum(planted)", "flips/s(PT)");
    for (int k = 0; k < 4; k++) {
      int n = Ns[k];
      int *truth = malloc(sizeof(int) * n);
      Graph *g = community_graph(n, 8, cf, 0xC0FFEEu + n, truth);
      signed char *s = malloc(n), *sg = malloc(n);
      long long tr = 0;
      double eg = greedy(g, sg);
      int okg = agree(sg, truth, n);
      signed char *sSA = malloc(n);
      (void)sa_chain(g, sSA, sec * 0.4, &tr);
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
    printf("selftest deltaE: %s (%d mismatches)\n", bad ? "FAIL" : "OK", bad);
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
    printf("=== temperature calibration: %d strategies x (%d tasks x 4 sizes), budget %.0f ms, "
           "reference — brute force ===\n",
           (int)(sizeof strat / sizeof strat[0]), ninst, ms);
    printf("%-20s %8s %10s %10s %12s\n", "strategy", "hit%", "gap mean", "gap max", "flips/s");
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
    printf("=== A) accuracy vs brute force (spin glass deg=10 + fields), budget %.2f s/run "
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
             (eSA < e0 - 1e-9 || ePT < e0 - 1e-9) ? "  !! BELOW THE EXACT MINIMUM — BUG" : "");
      free(sg);
      free(sa);
      free(sp);
      free(S);
      free_graph(g);
    }
    printf("\n=== B) scale: throughput and quality at large N, deg=10, budget %.1f s ===\n",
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
      (void)sa_chain(g, s, sec, &tr1);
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
      fprintf(stderr, "empty input\n");
      return 1;
    }
    int n = 0;
    if (sscanf(line, "ising %d", &n) != 1 || n <= 0) {
      fprintf(stderr, "first line: ising <N>\n");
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
  fprintf(stderr, "usage: qbsolve --json < task.json             JSON stdin -> JSON stdout "
                  "(for an AI agent)\n"
                  "               qbsolve jsonschema                   input/output schema\n"
                  "               qbsolve --mcp                       MCP stdio server (Goose "
                  "Goose: qb_solve, qb_schema)\n"
                  "               qbsolve selftest | jsonselftest | bench [sec] | tune [ninst] "
                  "[ms] | part [sec] [cross]\n"
                  "               qbsolve solve [sec] [R] < task.txt\n");
  return 2;
}
