#ifndef EAGLE_MATH_H_
#define EAGLE_MATH_H_

#include <stdint.h>
#include <stddef.h>

#include <immintrin.h>

#include "elk.h"

/*---------------------------------------------------------------------------------------------------------------------------
 *
 *                                                          Math
 *
 *-------------------------------------------------------------------------------------------------------------------------*/

#define EAGLE_POS_INF __builtin_inf()
#define EAGLE_NEG_INF (-__builtin_inf())
#define EAGLE_NAN     __builtin_nan("")
#define EAGLE_SUBNORM_MIN (0x0.0000000000001p-1022)
#define EAGLE_SUBNORM_MAX (0x0.fffffffffffffp-1022)

/*---------------------------------------------------------------------------------------------------------------------------
 *
 *                                                        Scalar
 *
 *-------------------------------------------------------------------------------------------------------------------------*/
#define eagle_isnan(x) eagle_isnan_bits(x)
static inline f64 eagle_nextafter(f64 x, f64 y);
static inline i64 f64_ulp_distance(f64 a, f64 b);
static inline b32 eagle_isnan_bits(f64 x);
static inline f64 eagle_nearbyint(f64 x);

static inline void eagle_twosum(f64 a, f64 b, f64 *s, f64 *e);

#define eagle_softplus(x) eagle_log1pexp(x)
static inline f64 eagle_exp(f64 x);                 /* exp(x)                                 */
static inline f64 eagle_expm1(f64 x);               /* exp(x) - 1                             */
static inline f64 eagle_log(f64 x);                 /* ln(x)                                  */
static inline f64 eagle_log1p(f64 x);               /* ln(1 + x)                              */
static inline f64 eagle_log1mexp(f64 x);            /* ln(1 - exp(-x))                        */ /* NOTE: common alternative formulations */
static inline f64 eagle_log1pexp(f64 x);            /* ln(1 + exp(x))                         */
static inline f64 eagle_logaddexp(f64 x, f64 y);    /* ln(exp(x) + exp(y))                    */ /* TODO */
static inline f64 eagle_logsumexp(size n, f64 *xs); /* ln(exp(x1) + exp(x2) + ... + exp(xn))  */ /* TODO */
static inline f64 eagle_logistic(f64 x);            /* ln(1 / (1 + exp(-x)))                  */ /* TODO */
static inline f64 eagle_loglogistic(f64 x);         /* ln(logistic(x))                        */ /* TODO */
static inline f64 eagle_logit(f64 x);               /* ln(x / (1 - x))                        */ /* TODO */

/* NOTE: Consider if needed
 * softmax: xi -> exp(xi) / sum(exp(xj) for all j) 
 * softmax where inputs are in the log domain
 * softmax where inputs and outputs are in the log domain
 */

/*---------------------------------------------------------------------------------------------------------------------------
 *
 *                                                         AVX2
 *
 *-------------------------------------------------------------------------------------------------------------------------*/
#ifdef __AVX2__

static inline __m256d eagle_avx2_negate_pd(__m256d v);
static inline void eagle_avx2_twosum(__m256d a, __m256d b, __m256d *s, __m256d *e);

static inline __m256d eagle_avx2_exp_pd(__m256d x);
static inline __m256d eagle_avx2_expm1_pd(__m256d x);
static inline __m256d eagle_avx2_log_pd(__m256d x);
static inline __m256d eagle_avx2_log1p_pd(__m256d x);
static inline __m256d eagle_avx2_log1mexp_pd(__m256d x);
static inline __m256d eagle_avx2_log1pexp(f64 x);

#endif

/*---------------------------------------------------------------------------------------------------------------------------
 *
 *                                                        AVX512
 *
 *-------------------------------------------------------------------------------------------------------------------------*/
#if ELK_AVX_512 

static inline __m512d eagle_avx512_negate_pd(__m512d v);
static inline void eagle_avx512_twosum(__m512d a, __m512d b, __m512d *s, __m512d *e);

static inline __m512d eagle_avx512_exp_pd(__m512d x);
static inline __m512d eagle_avx512_expm1_pd(__m512d x);
static inline __m512d eagle_avx512_log_pd(__m512d x);
static inline __m512d eagle_avx512_log1p_pd(__m512d x);
static inline __m512d eagle_avx512_log1mexp_pd(__m512d x);
static inline __m256d eagle_avx512_log1pexp(f64 x);

#endif

/*---------------------------------------------------------------------------------------------------------------------------
 *
 *                                                       Test Only
 *
 *-------------------------------------------------------------------------------------------------------------------------*/
static inline f64 test_std_log1mexp(f64 x);
static inline f64 test_std_log1pexp(f64 x);

/*---------------------------------------------------------------------------------------------------------------------------
 *
 *                                                    Implementations
 *
 *-------------------------------------------------------------------------------------------------------------------------*/

static inline f64
eagle_nextafter(f64 x, f64 y) 
{
    /* Handle NaNs */
    if (x != x || y != y) return x + y; 
    if (x == y) return y;

    /* View double bits as a 64-bit unsigned integer */
    union { f64 d; u64 u; } ux;
    ux.d = x;

    if (x == 0.0)
    {
        /* From 0, step to the smallest subnormal magnitude */
        /* Sign is determined by the direction of y         */
        ux.u = 1ULL; 
        if (y < 0.0) ux.u |= 0x8000000000000000ULL;
        return ux.d;
    }

    /* Determine if we need to increase or decrease the absolute magnitude */
    /* x > 0 and x < y  --> Increase magnitude                             */
    /* x < 0 and x > y  --> Increase magnitude (becomes more negative)     */
    if ((x > 0.0) == (x < y))
    {
        ux.u++; /* Incrementing moves magnitude away from 0 */
    } else {
        ux.u--; /* Decrementing moves magnitude toward 0    */
    }

    return ux.d;
}

static inline i64
f64_ulp_distance(f64 a, f64 b)
{
    if (a == b || (eagle_isnan(a) && eagle_isnan(b))) { return 0; }

    /* Make both numbers positive for the integer view (or handle the sign bit carefully) */
    union { f64 f; i64 i; } ua = {a}, ub = {b};

    /* Two's-complement ordering of IEEE-754 numbers (this is the standard integer-distance trick) */
    if (ua.i < 0) { ua.i = 0x8000000000000000LL - ua.i; }
    if (ub.i < 0) { ub.i = 0x8000000000000000LL - ub.i; }

    i64 dist = ua.i - ub.i;
    return dist < 0 ? -dist : dist;
}

static inline b32 
eagle_isnan_bits(f64 x)
{
    union { f64 d; u64 u; } pun;
    
    pun.d = x;
    /* Exponent mask: 0x7FF0000000000000ULL and Mantissa mask: 0x000FFFFFFFFFFFFFULL */
    return ((pun.u & 0x7FF0000000000000ULL) == 0x7FF0000000000000ULL) & ((pun.u & 0x000FFFFFFFFFFFFFULL) != 0ULL);
}


static inline f64
eagle_nearbyint(f64 x)
{
    /* 2^52 represents the threshold where a f64 no longer has fractional bits */
    f64 const magic = +0x1.0000000000000p+0052;
    
    /* Handle negative numbers by tracking the sign bit */
    /* This ensures correct behavior and preserves signed zeros (-0.0) */
    f64 abs_x = (x < 0.0) ? -x : x;

    if (abs_x < magic)
    {
        f64 r = abs_x + magic;
        r -= magic;
        return (x < 0.0) ? -r : r;
    }
    
    /* If x is already larger than 2^52, it has no fractional part, 
       or it is already an Inf/NaN. Return it unmodified. */
    return x;
}

static inline void
eagle_twosum(f64 a, f64 b, f64 *s, f64 *e)
{
    f64 sum = a + b;
    f64 b_virtual = sum - a;
    f64 a_virtual = sum - b_virtual;
    f64 b_roundoff = b - b_virtual;
    f64 a_roundoff = a - a_virtual;
    *s = sum;
    *e = a_roundoff + b_roundoff;
}

static inline f64
test_std_log1mexp(f64 x)
{

    if(eagle_isnan(x) | (x < 0.0)) { return EAGLE_NAN; }
    if(x == 0.0) { return EAGLE_NEG_INF; }
    if(x == EAGLE_POS_INF) { return 0.0; }

    f64 const ln2 = 0x1.62e42fefa39efp-1;   /* ln(2) */

    if(x <= ln2)
    {
        f64 const y = x < 0x1p-52 ? x : -expm1(-x);
        return log(y);
    }
    else
    {
        return log1p(-exp(-x));
    }
}


static inline f64 
test_std_log1pexp(f64 x)
{
    if(x == EAGLE_NEG_INF) { return 0.0; }

    f64 const THR = 37.0;

    b32 const pos = (x > 0.0);
    f64 const u = pos ? -x : x;
    f64 const addend = pos ? x : 0.0;

    f64 const u_eval = (x > THR) ? -THR : u;
    f64 const tail = (x > THR) ? 0.0 : log1p(2.0 + expm1(u_eval));

    f64 const out = addend + tail;

    return out;
}

#ifdef __AVX2__

static inline __m256d
eagle_avx2_negate_pd(__m256d v)
{
    /* Creates a vector of [ -0.0, -0.0, -0.0, -0.0 ] (0x8000000000000000ULL per lane) */
    __m256d const sign_mask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x8000000000000000ULL));
    return _mm256_xor_pd(v, sign_mask);
}

static inline void
eagle_avx2_twosum(__m256d a, __m256d b, __m256d *s, __m256d *e)
{
    __m256d sum        = _mm256_add_pd(a, b);
    __m256d b_virtual  = _mm256_sub_pd(sum, a);
    __m256d a_virtual  = _mm256_sub_pd(sum, b_virtual);
    __m256d b_roundoff = _mm256_sub_pd(b, b_virtual);
    __m256d a_roundoff = _mm256_sub_pd(a, a_virtual);
    *s = sum;
    *e = _mm256_add_pd(a_roundoff, b_roundoff);
}

#endif

#if ELK_AVX_512

static inline __m512d 
eagle_avx512_negate_pd(__m512d v)
{
    __m512i sign_mask = _mm512_set1_epi64(0x8000000000000000ULL);
    __m512i vi = _mm512_castpd_si512(v);
    return _mm512_castsi512_pd(_mm512_xor_si512(vi, sign_mask));
}

static inline void
eagle_avx512_twosum(__m512d a, __m512d b, __m512d *s, __m512d *e)
{
    __m512d sum        = _mm512_add_pd(a, b);
    __m512d b_virtual  = _mm512_sub_pd(sum, a);
    __m512d a_virtual  = _mm512_sub_pd(sum, b_virtual);
    __m512d b_roundoff = _mm512_sub_pd(b, b_virtual);
    __m512d a_roundoff = _mm512_sub_pd(a, a_virtual);
    *s = sum;
    *e = _mm512_add_pd(a_roundoff, b_roundoff);
}

#endif

#endif

