/* Scalar log, exp, sin, cos and integer pow, written so they vectorize. */
#ifndef NUMC_MATH_HELPERS_H
#define NUMC_MATH_HELPERS_H

#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* -- log (fdlibm) ------------------------------------------------------
 *
 * Split x = 2^k * m with m in [sqrt(2)/2, sqrt(2)), then with f = m - 1 and
 * s = f / (2 + f): log(x) = k*ln2 + f - f*f/2 + s*(f*f/2 + R(s*s)).
 * lg1.. are the fdlibm coefficients of R. Error: below 0.5 ULP for float with
 * 4 of them, below 1 ULP for double with 7. Gives -inf for 0
 * and NaN below 0. Written without branches so that loops vectorize. */

static inline float _log_f32(float x) {
  static const float ln2 = 6.9314718056e-01f,
                     lg1 = 6.6666668653e-01f, /* 0x3F2AAAAB */
      lg2 = 4.0000004172e-01f,                /* 0x3ECCCCCD */
      lg3 = 2.8571429849e-01f,                /* 0x3E924925 */
      lg4 = 2.2222198009e-01f;                /* 0x3E638E29 */

  /* Scale subnormal numbers up to normal ones. */
  const bool tiny = x < FLT_MIN;
  const float y = tiny ? x * 0x1p23f : x;

  /* Argument reduction: x = 2^k * m, m in [sqrt(2)/2, sqrt(2)) */
  uint32_t ix;
  memcpy(&ix, &y, sizeof ix);
  int k = (int)((ix >> 23) & 0xffu) - 127 - (tiny ? 23 : 0);
  ix = (ix & 0x007fffffu) | 0x3f800000u; /* set biased exponent to 0 */
  float m;
  memcpy(&m, &ix, sizeof m);
  if (m > 1.41421356f) {
    m *= 0.5f;
    k++;
  }
  float f = m - 1.0f;

  float s = f / (2.0f + f);
  float z = s * s;
  float w = z * z;
  float t1 = w * (lg2 + w * lg4);
  float t2 = z * (lg1 + w * lg3);
  float r = t1 + t2;
  float hfsq = 0.5f * f * f;
  const float res = (float)k * ln2 + f - hfsq + s * (hfsq + r);
  const float special = x == 0.0f ? -INFINITY : (x < 0.0f ? NAN : x);
  return x > 0.0f && x <= FLT_MAX ? res : special;
}

static inline double _log_f64(double x) {
  static const double ln2 = 6.9314718055994530942e-01,
                      lg1 = 6.666666666666735130e-01, /* 0x3FE5555555555593 */
      lg2 = 3.999999999940941908e-01,                 /* 0x3FD999999997FA04 */
      lg3 = 2.8571428743662391490e-01,                /* 0x3FD2492494229359 */
      lg4 = 2.222219843214978396e-01,                 /* 0x3FCC71C51D8E78AF */
      lg5 = 1.8183572161618050120e-01,                /* 0x3FC7466496CB03DE */
      lg6 = 1.5313837699209373320e-01,                /* 0x3FC39A09D078C69F */
      lg7 = 1.4798198605116585910e-01;                /* 0x3FC2F112DF3E5244 */

  /* Scale subnormal numbers up to normal ones. */
  const bool tiny = x < DBL_MIN;
  const double y = tiny ? x * 0x1p52 : x;

  /* Argument reduction: x = 2^k * m, m in [sqrt(2)/2, sqrt(2)) */
  uint64_t ix;
  memcpy(&ix, &y, sizeof ix);
  int k = (int)((ix >> 52) & 0x7ffULL) - 1023 - (tiny ? 52 : 0);
  ix = (ix & 0x000fffffffffffffULL) | 0x3ff0000000000000ULL;
  double m;
  memcpy(&m, &ix, sizeof m);
  if (m > 1.4142135623730951) {
    m *= 0.5;
    k++;
  }
  double f = m - 1.0;

  double s = f / (2.0 + f);
  double z = s * s;
  double w = z * z;
  double t1 = w * (lg2 + w * (lg4 + w * lg6));
  double t2 = z * (lg1 + w * (lg3 + w * (lg5 + w * lg7)));
  double r = t1 + t2;
  double hfsq = 0.5 * f * f;
  const double res = (double)k * ln2 + f - hfsq + s * (hfsq + r);
  const double special = x == 0.0 ? -INFINITY : (x < 0.0 ? NAN : x);
  return x > 0.0 && x <= DBL_MAX ? res : special;
}

/* -- exp (Cephes) ------------------------------------------------------
 *
 * Split x = n*ln2 + r with |r| <= ln2/2, then exp(x) = 2^n * P(r). ln2 is
 * stored in two parts so that n*ln2 loses no digits.
 * Float uses 6 fitted coefficients, double the Taylor terms 1/2! to 1/12!.
 * Error: below 1 ULP. */

static inline float _exp_f32(float x) {
  static const float log2e = 1.44269504088896341f, /* log2(e) = 1/ln2 */
      ln2hi = 6.93359375000000000e-1f, /* ln2 upper half (355/512, exact)    */
      ln2lo = -2.12194440e-4f,         /* ln2 lower half                     */
      /* Remez-optimized Horner coefficients (Cephes / Julien Pommier)       */
      p0 = 1.9875691500e-4f, p1 = 1.3981999507e-3f, p2 = 8.3334519073e-3f,
                     p3 = 4.1665795894e-2f, p4 = 1.6666665459e-1f,
                     p5 = 5.0000001201e-1f;

  if (isnan(x))
    return x;
  /* 88.376 keeps n at 127 or less, the largest float exponent. -87.336 is the
   * log of the smallest normal float. */
  if (x > 88.3762626647949f)
    return 1.0f / 0.0f; /* +inf */
  if (x < -87.33654475f)
    return 0.0f;

  /* Step 1: argument reduction */
  float n = roundf(x * log2e);

  /* Step 2: compensated subtraction (two-part ln2 avoids cancellation) */
  float r = x - n * ln2hi;
  r = r - n * ln2lo;

  /* Step 3: Horner polynomial for exp(r), |r| <= ln2/2 */
  float p = p0;
  p = p * r + p1;
  p = p * r + p2;
  p = p * r + p3;
  p = p * r + p4;
  p = p * r + p5;
  p = p * r * r + r + 1.0f;

  /* Step 4: scale by 2^n via IEEE 754 exponent field (bits 23-30) */
  int32_t ni = (int32_t)n;
  uint32_t bits;
  memcpy(&bits, &p, sizeof bits);
  bits += (uint32_t)((uint32_t)ni << 23);
  memcpy(&p, &bits, sizeof p);

  return p;
}

static inline double _exp_f64(double x) {
  static const double log2e = 1.44269504088896338700e+00,
                      ln2hi =
                          6.93147180369123816490e-01, /* lower 28 bits zero */
      ln2lo = 1.90821492927058770002e-10,             /* remainder          */
      /* Taylor coefficients 1/n! for n = 2..12 */
      c2 = 5.00000000000000000000e-01, c3 = 1.66666666666666666667e-01,
                      c4 = 4.16666666666666666667e-02,
                      c5 = 8.33333333333333333333e-03,
                      c6 = 1.38888888888888888889e-03,
                      c7 = 1.98412698412698412698e-04,
                      c8 = 2.48015873015873015873e-05,
                      c9 = 2.75573192239858906526e-06,
                      c10 = 2.75573192239858906526e-07,
                      c11 = 2.50521083854417187751e-08,
                      c12 = 2.08767569878680989792e-09;

  if (isnan(x))
    return x;
  /* Logs of the largest double and of the smallest normal one. */
  if (x > 709.782712893383996843)
    return 1.0 / 0.0; /* +inf */
  if (x < -708.3964185322641)
    return 0.0;

  /* Step 1: argument reduction */
  double n = round(x * log2e);

  /* Step 2: compensated subtraction */
  double r = x - n * ln2hi;
  r = r - n * ln2lo;

  /* Step 3: Horner polynomial for exp(r), |r| <= ln2/2 */
  double p = c12;
  p = p * r + c11;
  p = p * r + c10;
  p = p * r + c9;
  p = p * r + c8;
  p = p * r + c7;
  p = p * r + c6;
  p = p * r + c5;
  p = p * r + c4;
  p = p * r + c3;
  p = p * r + c2;
  p = p * r * r + r + 1.0;

  /* Step 4: scale by 2^n via IEEE 754 exponent field (bits 52-62) */
  int64_t ni = (int64_t)n;
  uint64_t bits;
  memcpy(&bits, &p, sizeof bits);
  bits += (uint64_t)((uint64_t)ni << 52);
  memcpy(&p, &bits, sizeof p);

  return p;
}

/* -- sin and cos (Cephes) ----------------------------------------------
 *
 * Subtract q * pi/2 to get r in [-pi/4, pi/4], then pick the sin or cos
 * polynomial and the sign from q & 3. pi/2 is stored in parts so that the
 * subtraction loses no digits.
 * Error: below 2 ULP for float up to |x| = 2^18, below 1 ULP for double up to
 * 2^52. Larger inputs lose accuracy. */

static inline float _sin_f32(float x) {
  /* Minimax coefficients for sin(r)/r on [-pi/4, pi/4] (Cephes) */
  static const float s1 = -1.6666654611e-01f, /* -1/3! */
      s2 = 8.3321608736e-03f,                 /* +1/5! */
      s3 = -1.9515295891e-04f,                /* -1/7! */
      s4 = 2.7557385942e-06f,                 /* +1/9! */
      s5 = -2.5050747676e-08f;                /* -1/11! */
  /* Minimax coefficients for cos(r) on [-pi/4, pi/4] (Cephes) */
  static const float c1 = 4.1666667908e-02f, /* 1/4! */
      c2 = -1.3888889225e-03f,               /* -1/6! */
      c3 = 2.4801587642e-05f,                /* 1/8! */
      c4 = -2.7557314297e-07f,               /* -1/10! */
      c5 = 2.0875723372e-09f;                /* 1/12! */
  /* Two-part pi/2 for compensated subtraction */
  static const float pio2_hi = 1.5703125000f, /* pi/2 upper (12 bits exact) */
      pio2_lo = 4.8367738724e-04f,            /* pi/2 lower half */
      fopi = 6.3661977237e-01f;               /* 2/pi */

  /* Step 1: range reduction — compute r = x - q*(pi/2), q in {0,1,2,3} */
  float xabs = x < 0.0f ? -x : x;
  int q = (int)(xabs * fopi + 0.5f);
  float r = xabs - (float)q * pio2_hi;
  r = r - (float)q * pio2_lo;
  float r2 = r * r;

  /* Step 2: polynomial evaluation */
  float sp =
      r * (1.0f + r2 * (s1 + r2 * (s2 + r2 * (s3 + r2 * (s4 + r2 * s5)))));
  float cp = 1.0f - 0.5f * r2 +
             r2 * r2 * (c1 + r2 * (c2 + r2 * (c3 + r2 * (c4 + r2 * c5))));

  /* Step 3: quadrant reconstruction */
  float s;
  int iq = q & 3;
  if (iq == 0)
    s = sp;
  else if (iq == 1)
    s = cp;
  else if (iq == 2)
    s = -sp;
  else
    s = -cp;

  /* Step 4: sign (sin is odd) */
  return x < 0.0f ? -s : s;
}

static inline float _cos_f32(float x) {
  static const float s1 = -1.6666654611e-01f, s2 = 8.3321608736e-03f,
                     s3 = -1.9515295891e-04f, s4 = 2.7557385942e-06f,
                     s5 = -2.5050747676e-08f;
  static const float c1 = 4.1666667908e-02f, c2 = -1.3888889225e-03f,
                     c3 = 2.4801587642e-05f, c4 = -2.7557314297e-07f,
                     c5 = 2.0875723372e-09f;
  static const float pio2_hi = 1.5703125000f, pio2_lo = 4.8367738724e-04f,
                     fopi = 6.3661977237e-01f;

  float xabs = x < 0.0f ? -x : x;
  int q = (int)(xabs * fopi + 0.5f);
  float r = xabs - (float)q * pio2_hi;
  r = r - (float)q * pio2_lo;
  float r2 = r * r;

  float sp =
      r * (1.0f + r2 * (s1 + r2 * (s2 + r2 * (s3 + r2 * (s4 + r2 * s5)))));
  float cp = 1.0f - 0.5f * r2 +
             r2 * r2 * (c1 + r2 * (c2 + r2 * (c3 + r2 * (c4 + r2 * c5))));

  /* cos quadrant reconstruction (cos is even so no sign fix for x < 0) */
  int iq = q & 3;
  if (iq == 0)
    return cp;
  else if (iq == 1)
    return -sp;
  else if (iq == 2)
    return -cp;
  else
    return sp;
}

static inline double _sin_f64(double x) {
  /* Minimax coefficients for sin(r)/r on [-pi/4, pi/4] */
  static const double s1 = -1.6666666666666631704e-01,
                      s2 = 8.3333333332248946124e-03,
                      s3 = -1.9841269841201840457e-04,
                      s4 = 2.7557319210152756119e-06,
                      s5 = -2.5052106798274584544e-08,
                      s6 = 1.6058936490371589114e-10,
                      s7 = -7.6429255133337702450e-13;
  /* Minimax coefficients for cos(r) on [-pi/4, pi/4] */
  static const double c1 = 4.1666666666666504759e-02,
                      c2 = -1.3888888888865301516e-03,
                      c3 = 2.4801587269650015869e-05,
                      c4 = -2.7557310529998689189e-07,
                      c5 = 2.0875662629079207189e-09,
                      c6 = -1.1359182816418784898e-11,
                      c7 = 4.4725281109379788459e-14;
  /* Three-part pi/2 for compensated subtraction */
  static const double pio2_hi = 1.57079632679489655800e+00, /* upper 28 bits */
      pio2_lo = 6.12323399573676603587e-17,                 /* remainder     */
      fopi = 6.36619772367581382433e-01;                    /* 2/pi          */

  double xabs = x < 0.0 ? -x : x;
  int q = (int)(xabs * fopi + 0.5);
  double r = xabs - (double)q * pio2_hi;
  r = r - (double)q * pio2_lo;
  double r2 = r * r;

  double sp =
      r *
      (1.0 +
       r2 * (s1 +
             r2 * (s2 +
                   r2 * (s3 + r2 * (s4 + r2 * (s5 + r2 * (s6 + r2 * s7)))))));
  double cp =
      1.0 - 0.5 * r2 +
      r2 * r2 *
          (c1 +
           r2 * (c2 + r2 * (c3 + r2 * (c4 + r2 * (c5 + r2 * (c6 + r2 * c7))))));

  double s;
  int iq = q & 3;
  if (iq == 0)
    s = sp;
  else if (iq == 1)
    s = cp;
  else if (iq == 2)
    s = -sp;
  else
    s = -cp;

  return x < 0.0 ? -s : s;
}

static inline double _cos_f64(double x) {
  static const double s1 = -1.6666666666666631704e-01,
                      s2 = 8.3333333332248946124e-03,
                      s3 = -1.9841269841201840457e-04,
                      s4 = 2.7557319210152756119e-06,
                      s5 = -2.5052106798274584544e-08,
                      s6 = 1.6058936490371589114e-10,
                      s7 = -7.6429255133337702450e-13;
  static const double c1 = 4.1666666666666504759e-02,
                      c2 = -1.3888888888865301516e-03,
                      c3 = 2.4801587269650015869e-05,
                      c4 = -2.7557310529998689189e-07,
                      c5 = 2.0875662629079207189e-09,
                      c6 = -1.1359182816418784898e-11,
                      c7 = 4.4725281109379788459e-14;
  static const double pio2_hi = 1.57079632679489655800e+00,
                      pio2_lo = 6.12323399573676603587e-17,
                      fopi = 6.36619772367581382433e-01;

  double xabs = x < 0.0 ? -x : x;
  int q = (int)(xabs * fopi + 0.5);
  double r = xabs - (double)q * pio2_hi;
  r = r - (double)q * pio2_lo;
  double r2 = r * r;

  double sp =
      r *
      (1.0 +
       r2 * (s1 +
             r2 * (s2 +
                   r2 * (s3 + r2 * (s4 + r2 * (s5 + r2 * (s6 + r2 * s7)))))));
  double cp =
      1.0 - 0.5 * r2 +
      r2 * r2 *
          (c1 +
           r2 * (c2 + r2 * (c3 + r2 * (c4 + r2 * (c5 + r2 * (c6 + r2 * c7))))));

  int iq = q & 3;
  if (iq == 0)
    return cp;
  else if (iq == 1)
    return -sp;
  else if (iq == 2)
    return -cp;
  else
    return sp;
}

/* -- Integer pow -------------------------------------------------------
 *
 * 8 and 16-bit: one step per exponent bit without branches, so the element loop
 * vectorizes. 32 and 64-bit would need 31 to 64 steps, so they stop at the
 * highest set bit instead, 4 steps for exponents up to 15. */

/* -- 8/16-bit: branchless fixed-iteration (vectorizable) ------------- */

#define DEFINE_POWI_SIGNED(NAME, CT, UCT, BITS)                   \
  [[gnu::always_inline]] static inline CT NAME(CT base, CT exp) { \
    int neg = exp < 0;                                            \
    UCT uexp = neg ? 0 : (UCT)exp;                                \
    UCT ubase = (UCT)base;                                        \
    UCT result = 1;                                               \
    for (int bit = 0; bit < BITS; bit++) {                        \
      UCT mask = -((uexp >> bit) & 1);                            \
      result *= ((ubase - 1) & mask) + 1;                         \
      ubase *= ubase;                                             \
    }                                                             \
    return neg ? 0 : (CT)result;                                  \
  }

#define DEFINE_POWI_UNSIGNED(NAME, UCT, BITS)                        \
  [[gnu::always_inline]] static inline UCT NAME(UCT base, UCT exp) { \
    UCT result = 1;                                                  \
    for (int bit = 0; bit < BITS; bit++) {                           \
      UCT mask = -((exp >> bit) & 1);                                \
      result *= ((base - 1) & mask) + 1;                             \
      base *= base;                                                  \
    }                                                                \
    return result;                                                   \
  }

DEFINE_POWI_SIGNED(_powi_i8, int8_t, uint8_t, 7)
DEFINE_POWI_SIGNED(_powi_i16, int16_t, uint16_t, 15)

DEFINE_POWI_UNSIGNED(_powi_u8, uint8_t, 8)
DEFINE_POWI_UNSIGNED(_powi_u16, uint16_t, 16)

/* -- 32/64-bit: variable-iteration with early exit (scalar, fast) ---- */

static inline int64_t _powi_signed(int64_t base, int64_t exp) {
  if (exp < 0)
    return 0;
  int64_t result = 1;
  while (exp > 0) {
    if (exp & 1)
      result *= base;
    base *= base;
    exp >>= 1;
  }
  return result;
}

static inline uint64_t _powi_unsigned(uint64_t base, uint64_t exp) {
  uint64_t result = 1;
  while (exp > 0) {
    if (exp & 1)
      result *= base;
    base *= base;
    exp >>= 1;
  }
  return result;
}

/* -- pow ---------------------------------------------------------------
 *
 * The vector log and exp are only right for ordinary numbers, so the kernels
 * check their input in blocks and redo the other elements one by one. */

constexpr size_t NUMC_MATH_BLOCK = 64;

#define DEFINE_POW_HELPERS(SFX, CT, MIN, MAX, POW, FABS)        \
  static inline CT _pow_##SFX(CT x, CT y) {                     \
    if (x >= (MIN) && x <= (MAX) && FABS(y) <= (MAX))           \
      return _exp_##SFX(y * _log_##SFX(x));                     \
    return POW(x, y);                                           \
  }                                                             \
  /* True if every x is positive, normal and finite. */         \
  static inline bool _all_normal_##SFX(const CT *x, size_t n) { \
    int ok = 1;                                                 \
    for (size_t i = 0; i < n; i++)                              \
      ok &= (x[i] >= (MIN)) & (x[i] <= (MAX));                  \
    return ok;                                                  \
  }                                                             \
  static inline bool _all_finite_##SFX(const CT *x, size_t n) { \
    int ok = 1;                                                 \
    for (size_t i = 0; i < n; i++)                              \
      ok &= (x[i] >= -(MAX)) & (x[i] <= (MAX));                 \
    return ok;                                                  \
  }

DEFINE_POW_HELPERS(f32, float, FLT_MIN, FLT_MAX, powf, fabsf)
DEFINE_POW_HELPERS(f64, double, DBL_MIN, DBL_MAX, pow, fabs)
#undef DEFINE_POW_HELPERS

#endif
