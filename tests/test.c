#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <mpfr.h>

#include "elk.h"
#include "magpie.h"
#include "coyote.h"
#include "packrat.h"

#include "eagle_test.h"
#include "../exp/exp.c"
#include "../expm1/expm1.c"
#include "../log/log.c"
#include "../log1p/log1p.c"
#include "../log1mexp/log1mexp.c"
#include "../log1pexp/log1pexp.c"

#include <immintrin.h>

_Static_assert(DBL_HAS_SUBNORM == 1, "Subnormal numbers not supported.");

static f64 const min_exp_arg = -0x1.74910d52d3050p+0009;
static f64 const max_exp_arg = +0x1.62e42fefa39efp+0009;

#define COUNT_TRIALS (8LL * 1000000LL)

typedef struct
{
    f64 true_value;
    f64 ulps_error;
} MpfrError;

static inline f64
ulp_error_vs_mpfr(f64 x, f64 my_val, mpfr_t mx, mpfr_t mtrue)
{
    mpfr_set_d(mx, x, MPFR_RNDN);
    /* … compute true value into mtrue … */

    mpfr_set_d(mx, my_val, MPFR_RNDN);
    mpfr_sub(mtrue, mtrue, mx, MPFR_RNDN);   /* true - mine */

    if (mpfr_zero_p(mx)) {
        /* measure in units of the smallest positive double */
        mpfr_mul_2si(mtrue, mtrue, 1074, MPFR_RNDN);
    } else {
        /* 2^(exp-53) is the normal ulp;
           for subnormals MPFR still gives the normalized exp,
           so we clamp the scale factor. */
        mpfr_exp_t e = mpfr_get_exp(mx);
        mpfr_exp_t scale = 53 - e;
        if (e < -1021)               /* subnormal */
            scale = 1074;
        mpfr_mul_2si(mtrue, mtrue, scale, MPFR_RNDN);
    }

    return mpfr_get_d(mtrue, MPFR_RNDN);
}

static inline f64
ulp_error_vs_mpfr_exp(f64 x, f64 my, mpfr_t mx, mpfr_t mt)
{
    mpfr_set_d(mx, x, MPFR_RNDN);
    mpfr_exp(mt, mx, MPFR_RNDN);
    return ulp_error_vs_mpfr(x, my, mx, mt);   /* uses the corrected version above */
}

void
test_exp_scalar(void)
{
    /* Test special cases */
    f64 test_result;
    test_result = eagle_exp(EAGLE_NAN);         PanicIf(!isnan(test_result));
    test_result = eagle_exp(EAGLE_POS_INF);     PanicIf(test_result != EAGLE_POS_INF);
    test_result = eagle_exp(max_exp_arg + 1.0); PanicIf(test_result != EAGLE_POS_INF);
    test_result = eagle_exp(EAGLE_NEG_INF);     PanicIf(test_result != 0.0);
    test_result = eagle_exp(min_exp_arg - 1.0); PanicIf(test_result != 0.0);

    /* Seed random number generator for reproducible results */
    ElkRandomState ran = elk_random_state_create(11);

    /* Set ranges to focus testing on, make sure each range receives adequate testing. */
    f64 min = min_exp_arg;          /* Negative inputs with representable outputs. */
    f64 mid1 = -EAGLE_SUBNORM_MAX;  /* Subnormals.                                 */
    f64 mid2 = EAGLE_SUBNORM_MAX;   /* Positive inputs with representable outputs. */
    f64 max = max_exp_arg;

    i64 count = 0;
    i64 count1 = 0;

    i64 const lows[3]  = {                0,     COUNT_TRIALS / 3, 2 * COUNT_TRIALS / 3 };
    i64 const highs[3] = { COUNT_TRIALS / 3, 2 * COUNT_TRIALS / 3,     COUNT_TRIALS     };
    f64 const mins[3]  = {  min, mid1, mid2 };
    f64 const maxs[3]  = { mid1, mid2,  max };

    /* Set up some reusable memory for mpfr testing. */
    mpfr_t mx, mexp;
    mpfr_init2(mx, 53);
    mpfr_init2(mexp, 200);

    for(size range = 0; range < ECO_ARRAY_SIZE(lows); ++range)
    {
        for(i64 i = lows[range]; i < highs[range]; ++i)
        {
            f64 const minr = mins[range];
            f64 const maxr = maxs[range];

            f64 x = minr + elk_random_state_uniform_f64(&ran) * (maxr - minr);
            f64 std_math = exp(x);
            f64 eagle_math = eagle_exp(x);

            i64 diff = f64_ulp_distance(std_math, eagle_math);
            ++count;

            if(diff > 0)
            {
                f64 mpfr_diff = ulp_error_vs_mpfr_exp(x, eagle_math, mx, mexp);
                diff = (i64)nearbyint(mpfr_diff);
                if(diff > 0) { ++count1; }

                if(diff > 1)
                {
                    fprintf(stderr, "scalar input: %a stdlib exp: %a custom exp: %a difference in ulps %ld\n",
                            x, std_math, eagle_math, diff);
                }
            }
        }
    }

    /* Clean up memory for mpfr */
    mpfr_clear(mx);
    mpfr_clear(mexp);

    fprintf(stdout, "     exp - Scalar |  %5.2lf%% of cases were 1 ULP off\n", (f64)count1 / (f64)count * 100.0); fflush(stdout);
}

static inline f64
ulp_error_vs_mpfr_log(f64 x, f64 my, mpfr_t mx, mpfr_t mt)
{
    mpfr_set_d(mx, x, MPFR_RNDN);
    mpfr_log(mt, mx, MPFR_RNDN);
    return ulp_error_vs_mpfr(x, my, mx, mt);
}

void
test_log_scalar(void)
{
    /* Test special cases */
    f64 test_result;
    test_result = eagle_log(EAGLE_NAN);     PanicIf(!isnan(test_result));
    test_result = eagle_log(-1.0);          PanicIf(!isnan(test_result));
    test_result = eagle_log(0.0);           PanicIf(test_result != EAGLE_NEG_INF);
    test_result = eagle_log(EAGLE_POS_INF); PanicIf(test_result != EAGLE_POS_INF);

    /* Seed random number generator for reproducible results */
    ElkRandomState ran = elk_random_state_create(11);

    /* Set ranges to focus testing on, make sure each range receives adequate testing. */
    f64 const min = EAGLE_SUBNORM_MIN;  /* Subnormals                  */
    f64 const mid1 = EAGLE_SUBNORM_MAX; /* Subnormal to reduced range. */
    f64 const mid2 = sqrt(2.0) / 2.0;   /* Reduced range.              */
    f64 const mid3 = sqrt(2.0);         /* Reduce range to max double  */
    f64 const max = DBL_MAX;

    i64 count = 0;
    i64 count1 = 0;

    i64 const lows[4]  = {                0, COUNT_TRIALS / 4,     COUNT_TRIALS / 2, 3 * COUNT_TRIALS / 4 };
    i64 const highs[4] = { COUNT_TRIALS / 4, COUNT_TRIALS / 2, 3 * COUNT_TRIALS / 4,     COUNT_TRIALS     };
    f64 const mins[4]  = {  min, mid1, mid2, mid3 };
    f64 const maxs[4]  = { mid1, mid2, mid3,  max };

    /* Set up some reusable memory for mpfr testing. */
    mpfr_t mx, mlog;
    mpfr_init2(mx, 53);
    mpfr_init2(mlog, 200);

    for(size range = 0; range < ECO_ARRAY_SIZE(lows); ++range)
    {
        for(i64 i = lows[range]; i < highs[range]; ++i)
        {
            f64 const minr = mins[range];
            f64 const maxr = maxs[range];

            f64 x = minr + elk_random_state_uniform_f64(&ran) * (maxr - minr);
            f64 std_math = log(x);
            f64 eagle_math = eagle_log(x);

            i64 diff = f64_ulp_distance(std_math, eagle_math);
            ++count;

            if(diff > 0)
            {
                f64 mpfr_diff = ulp_error_vs_mpfr_log(x, eagle_math, mx, mlog);
                diff = (i64)nearbyint(mpfr_diff);
                if(diff > 0) { ++count1; }

                if(diff > 1)
                {
                    fprintf(stderr, "scalar input: %a stdlib log: %a log: %a diff in ulps %ld (%.2lf - mpfr)\n",
                            x, std_math, eagle_math, diff, mpfr_diff);
                }
            }
        }
    }

    /* Clean up memory for mpfr */
    mpfr_clear(mx);
    mpfr_clear(mlog);

    fprintf(stdout, "     log - Scalar |  %5.2lf%% of cases were 1 ULP off\n", (f64)count1 / (f64)count * 100.0); fflush(stdout);
}

static inline f64
ulp_error_vs_mpfr_expm1(f64 x, f64 my, mpfr_t mx, mpfr_t mt)
{
    mpfr_set_d(mx, x, MPFR_RNDN);
    mpfr_expm1(mt, mx, MPFR_RNDN);
    return ulp_error_vs_mpfr(x, my, mx, mt);
}

void
test_expm1_scalar(void)
{
    /* Test special cases */
    f64 test_result;
    test_result = eagle_expm1(EAGLE_NAN);         PanicIf(!isnan(test_result));
    test_result = eagle_expm1(EAGLE_POS_INF);     PanicIf(test_result != EAGLE_POS_INF);
    test_result = eagle_expm1(max_exp_arg + 1.0); PanicIf(test_result != EAGLE_POS_INF);
    test_result = eagle_expm1(EAGLE_NEG_INF);     PanicIf(test_result != -1.0);
    test_result = eagle_expm1(min_exp_arg - 1.0); PanicIf(test_result != -1.0);

    /* Seed random number generator for reproducible results */
    ElkRandomState ran = elk_random_state_create(11);

    /* Set ranges to focus testing on, make sure each range receives adequate testing. */
    f64 min = min_exp_arg;          /* Negative inputs with representable outputs. */
    f64 mid1 = -EAGLE_SUBNORM_MAX;  /* Subnormals.                                 */
    f64 mid2 = EAGLE_SUBNORM_MAX;   /* Positive inputs with representable outputs. */
    f64 max = max_exp_arg;

    i64 count = 0;
    i64 count1 = 0;

    i64 const lows[3]  = {                0,     COUNT_TRIALS / 3, 2 * COUNT_TRIALS / 3 };
    i64 const highs[3] = { COUNT_TRIALS / 3, 2 * COUNT_TRIALS / 3,     COUNT_TRIALS     };
    f64 const mins[3]  = {  min, mid1, mid2 };
    f64 const maxs[3]  = { mid1, mid2,  max };

    /* Set up some reusable memory for mpfr testing. */
    mpfr_t mx, mexp;
    mpfr_init2(mx, 53);
    mpfr_init2(mexp, 200);

    for(size range = 0; range < ECO_ARRAY_SIZE(lows); ++range)
    {
        for(i64 i = lows[range]; i < highs[range]; ++i)
        {
            f64 const minr = mins[range];
            f64 const maxr = maxs[range];

            f64 x = minr + elk_random_state_uniform_f64(&ran) * (maxr - minr);
            f64 std_math = expm1(x);
            f64 eagle_math = eagle_expm1(x);

            i64 diff = f64_ulp_distance(std_math, eagle_math);
            ++count;

            if(diff > 0)
            {
                f64 mpfr_diff = ulp_error_vs_mpfr_expm1(x, eagle_math, mx, mexp);
                diff = (i64)nearbyint(mpfr_diff);
                if(diff > 0) { ++count1; }

                if(diff > 1)
                {
                    fprintf(stderr, "scalar input: %a stdlib expm1: %a custom expm1: %a difference in ulps %ld\n",
                            x, std_math, eagle_math, diff);
                }
            }
        }
    }

    /* Clean up memory for mpfr */
    mpfr_clear(mx);
    mpfr_clear(mexp);

    fprintf(stdout, "   expm1 - Scalar |  %5.2lf%% of cases were 1 ULP off\n", (f64)count1 / (f64)count * 100.0); fflush(stdout);
}

static inline f64
ulp_error_vs_mpfr_log1p(f64 x, f64 my, mpfr_t mx, mpfr_t mt)
{
    mpfr_set_d(mx, x, MPFR_RNDN);
    mpfr_log1p(mt, mx, MPFR_RNDN);
    return ulp_error_vs_mpfr(x, my, mx, mt);
}

void
test_log1p_scalar(void)
{
    /* Test special cases */
    f64 test_result;
    test_result = eagle_log1p(EAGLE_NAN);     PanicIf(!isnan(test_result));
    test_result = eagle_log1p(-1.01);         PanicIf(!isnan(test_result));
    test_result = eagle_log1p(-1.0);          PanicIf(test_result != EAGLE_NEG_INF);
    test_result = eagle_log1p(EAGLE_POS_INF); PanicIf(test_result != EAGLE_POS_INF);

    /* Seed random number generator for reproducible results */
    ElkRandomState ran = elk_random_state_create(11);

    /* Set ranges to focus testing on, make sure each range receives adequate testing. */
    f64 const min = EAGLE_SUBNORM_MIN;  /* Subnormals                  */
    f64 const mid1 = EAGLE_SUBNORM_MAX; /* Subnormal to reduced range. */
    f64 const mid2 = sqrt(2.0) / 2.0;   /* Reduced range.              */
    f64 const mid3 = sqrt(2.0);         /* Reduce range to max double  */
    f64 const max = DBL_MAX;

    i64 count = 0;
    i64 count1 = 0;

    i64 const lows[4]  = {                0, COUNT_TRIALS / 4,     COUNT_TRIALS / 2, 3 * COUNT_TRIALS / 4 };
    i64 const highs[4] = { COUNT_TRIALS / 4, COUNT_TRIALS / 2, 3 * COUNT_TRIALS / 4,     COUNT_TRIALS     };
    f64 const mins[4]  = {  min, mid1, mid2, mid3 };
    f64 const maxs[4]  = { mid1, mid2, mid3,  max };

    /* Set up reusable mpfr variables */
    mpfr_t mx, mlog1p;
    mpfr_init2(mx, 53);
    mpfr_init2(mlog1p, 200);

    for(size range = 0; range < ECO_ARRAY_SIZE(lows); ++range)
    {
        for(i64 i = lows[range]; i < highs[range]; ++i)
        {
            f64 const minr = mins[range];
            f64 const maxr = maxs[range];

            f64 x = minr + elk_random_state_uniform_f64(&ran) * (maxr - minr);
            f64 std_math = log1p(x);
            f64 eagle_math = eagle_log1p(x);

            i64 diff = f64_ulp_distance(std_math, eagle_math);
            ++count;

            if(diff > 0) 
            {
                f64 mpfr_diff = ulp_error_vs_mpfr_log1p(x, eagle_math, mx, mlog1p);
                diff = (i64)nearbyint(mpfr_diff);
                if(diff > 0) { ++count1; }

                if(diff > 1)
                {
                    fprintf(stderr, "scalar input: %a stdlib log1p: %a custom log1p: %a difference in ulps %ld\n",
                            x, std_math, eagle_math, diff);
                }
            }
        }
    }

    /* Free up mpfr memory */
    mpfr_clear(mx);
    mpfr_clear(mlog1p);

    fprintf(stdout, "   log1p - Scalar |  %5.2lf%% of cases were 1 ULP off\n", (f64)count1 / (f64)count * 100.0); fflush(stdout);
}

static inline f64
ulp_error_vs_mpfr_log1mexp(f64 x, f64 my, mpfr_t mx, mpfr_t mt)
{
    mpfr_set_d(mx, x, MPFR_RNDN);
    mpfr_neg(mx, mx, MPFR_RNDN);
    mpfr_expm1(mt, mx, MPFR_RNDN);
    mpfr_neg(mt, mt, MPFR_RNDN);
    mpfr_log(mt, mt, MPFR_RNDN);
    return ulp_error_vs_mpfr(x, my, mx, mt);
}

void
test_log1mexp_scalar(void)
{
    /* Test special cases */
    f64 test_result;
    test_result = eagle_log1mexp(EAGLE_NAN);     PanicIf(!isnan(test_result));
    test_result = eagle_log1mexp(-1.0);          PanicIf(!isnan(test_result));
    test_result = eagle_log1mexp(0.0);           PanicIf(test_result != EAGLE_NEG_INF);
    test_result = eagle_log1mexp(EAGLE_POS_INF); PanicIf(test_result != 0.0);

    /* Seed random number generator for reproducible results */
    ElkRandomState ran = elk_random_state_create(11);

    /* Set ranges to focus testing on, make sure each range receives adequate testing. */
    f64 const min = EAGLE_SUBNORM_MIN;  /* Subnormals.        */
    f64 const mid1 = EAGLE_SUBNORM_MAX; /* Rest of the range. */
    f64 const max = DBL_MAX;

    i64 count = 0;
    i64 count1 = 0;

    i64 const lows[2]  = {                0, COUNT_TRIALS / 4 };
    i64 const highs[2] = { COUNT_TRIALS / 4, COUNT_TRIALS     };
    f64 const mins[2]  = {  min, mid1 };
    f64 const maxs[2]  = { mid1,  max };

    /* Set up memory and variables for mpfr */
    mpfr_t mx, mt;
    mpfr_init2(mx, 53);
    mpfr_init2(mt, 256);

    for(size range = 0; range < ECO_ARRAY_SIZE(lows); ++range)
    {
        for(i64 i = lows[range]; i < highs[range]; ++i)
        {
            f64 const minr = mins[range];
            f64 const maxr = maxs[range];

            f64 x = minr + elk_random_state_uniform_f64(&ran) * (maxr - minr);
            f64 std_math = test_std_log1mexp(x);
            f64 eagle_math = eagle_log1mexp(x);

            i64 diff = f64_ulp_distance(std_math, eagle_math);
            ++count;

            if(diff > 0) 
            {
                f64 mpfr_diff = ulp_error_vs_mpfr_log1mexp(x, eagle_math, mx, mt);
                diff = (i64)nearbyint(mpfr_diff);
                if(diff > 0) { ++count1; }

                if(diff > 1)
                {
                    fprintf(stderr, "scalar input: %a stdlib log1mexp: %a custom log1mexp: %a difference in ulps %ld\n",
                            x, std_math, eagle_math, diff);
                }
            }
        }
    }

    /* Clean up mpfr memory */
    mpfr_clears(mx, mt, (mpfr_ptr)0);

    fprintf(stdout, "log1mexp - Scalar |  %5.2lf%% of cases were 1 ULP off\n", (f64)count1 / (f64)count * 100.0); fflush(stdout);
}

static inline MpfrError
ulp_error_vs_mpfr_log1pexp(f64 x, f64 my, mpfr_t mx, mpfr_t mt)
{
    MpfrError err = {0};

    mpfr_set_d(mx, x, MPFR_RNDN);
    mpfr_exp(mt, mx, MPFR_RNDN);
    mpfr_log1p(mt, mt, MPFR_RNDN);
    err.true_value = mpfr_get_d(mt, MPFR_RNDN);
    err.ulps_error = ulp_error_vs_mpfr(x, my, mx, mt);

    return err;
}

void
test_log1pexp_scalar(void)
{
    /* Test special cases */
    f64 test_result;
    test_result = eagle_log1pexp(EAGLE_NAN);     PanicIf(!isnan(test_result));
    test_result = eagle_log1pexp(EAGLE_NEG_INF); PanicIf(test_result != 0.0);
    test_result = eagle_log1pexp(EAGLE_POS_INF); PanicIf(test_result != EAGLE_POS_INF);

    /* Seed random number generator for reproducible results */
    ElkRandomState ran = elk_random_state_create(11);

    /* Set ranges to focus testing on, make sure each range receives adequate testing. */
    f64 const min = -DBL_MAX;             /* Large negatives.     */
    f64 const mid1 = -37.0;               /* Not large negatives. */
    f64 const mid2 = -EAGLE_SUBNORM_MAX;  /* Subnormals.          */
    f64 const mid3 = EAGLE_SUBNORM_MAX;   /* Not large positives. */
    f64 const mid4 = 37.0;                /* Large positives.     */
    f64 const max = DBL_MAX;

    i64 count = 0;
    i64 count1 = 0;

    i64 const lows[5]  = {                0,     COUNT_TRIALS / 5, 2 * COUNT_TRIALS / 5, 3 * COUNT_TRIALS / 5, 4 * COUNT_TRIALS / 5 };
    i64 const highs[5] = { COUNT_TRIALS / 5, 2 * COUNT_TRIALS / 5, 3 * COUNT_TRIALS / 5, 4 * COUNT_TRIALS / 5,     COUNT_TRIALS     };
    f64 const mins[5]  = {  min, mid1, mid2, mid3, mid4 };
    f64 const maxs[5]  = { mid1, mid2, mid3, mid4,  max };

    /* Set up memory and variables for mpfr */
    mpfr_t mx, mt;
    mpfr_init2(mx, 53);
    mpfr_init2(mt, 256);

    for(size range = 0; range < ECO_ARRAY_SIZE(lows); ++range)
    {
        for(i64 i = lows[range]; i < highs[range]; ++i)
        {
            f64 const minr = mins[range];
            f64 const maxr = maxs[range];

            f64 x = minr + elk_random_state_uniform_f64(&ran) * (maxr - minr);

            f64 eagle_math = eagle_log1pexp(x);
            MpfrError result = ulp_error_vs_mpfr_log1pexp(x, eagle_math, mx, mt);
            i64 diff = (i64)nearbyint(result.ulps_error);

            ++count;

            if(diff > 0) 
            {
                ++count1; 

                if(diff > 1)
                {
                    fprintf(stderr, "scalar input: %a stdlib log1pexp: %a custom log1pexp: %a difference in ulps %ld\n",
                            x, result.true_value, eagle_math, diff);
                }
            }
        }
    }

    /* Clean up mpfr memory */
    mpfr_clears(mx, mt, (mpfr_ptr)0);

    fprintf(stdout, "log1pexp - Scalar |  %5.2lf%% of cases were 1 ULP off\n", (f64)count1 / (f64)count * 100.0); fflush(stdout);
}

#ifdef __AVX2__ 

typedef union
{
    __m256d vec;
    f64 arr[4];
} Vec256Pun;

void
test_exp_avx2(void)
{
    /* Test special cases */
    Vec256Pun test_x = {0};
    Vec256Pun test_result = {0};
    test_x.arr[0] = EAGLE_NAN;
    test_x.arr[1] = EAGLE_POS_INF;
    test_x.arr[2] = max_exp_arg + 1.0;
    test_x.arr[3] = EAGLE_NEG_INF;

    test_result.vec = eagle_avx2_exp_pd(test_x.vec);
    PanicIf(!isnan(test_result.arr[0]));
    PanicIf(test_result.arr[1] != EAGLE_POS_INF);
    PanicIf(test_result.arr[2] != EAGLE_POS_INF);
    PanicIf(test_result.arr[3] != 0.0);

    test_x.arr[0] = min_exp_arg - 1.0;
    test_result.vec = eagle_avx2_exp_pd(test_x.vec);
    PanicIf(test_result.arr[0] != 0.0);

    /* Seed random number generator for reproducible results */
    ElkRandomState ran = elk_random_state_create(11);

    /* Set ranges to focus testing on, make sure each range receives adequate testing. */
    f64 min = min_exp_arg;          /* Negative inputs with representable outputs. */
    f64 mid1 = -EAGLE_SUBNORM_MAX;  /* Subnormals.                                 */
    f64 mid2 = EAGLE_SUBNORM_MAX;   /* Positive inputs with representable outputs. */
    f64 max = max_exp_arg;

    i64 count = 0;
    i64 count1 = 0;

    i64 const lows[3]  = {                0,     COUNT_TRIALS / 3, 2 * COUNT_TRIALS / 3 };
    i64 const highs[3] = { COUNT_TRIALS / 3, 2 * COUNT_TRIALS / 3,     COUNT_TRIALS     };
    f64 const mins[3]  = {  min, mid1, mid2 };
    f64 const maxs[3]  = { mid1, mid2,  max };

    /* Set up some reusable memory for mpfr testing. */
    mpfr_t mx, mexp;
    mpfr_init2(mx, 53);
    mpfr_init2(mexp, 200);

    for(size range = 0; range < ECO_ARRAY_SIZE(lows); ++range)
    {
        for(i64 i = lows[range]; i < highs[range]; ++i)
        {
            f64 const minr = mins[range];
            f64 const maxr = maxs[range];

            Vec256Pun x = {0};
            Vec256Pun eagle_math = {0};
            f64 std_math[4] = {0};

            for(i32 j = 0; j < 4; ++j)
            {
                x.arr[j] = minr + elk_random_state_uniform_f64(&ran) * (maxr - minr);
                std_math[j] = exp(x.arr[j]);
            }

            eagle_math.vec = eagle_avx2_exp_pd(x.vec);

            for(i32 j = 0; j < 4; ++j)
            {
                i64 diff = f64_ulp_distance(std_math[j], eagle_math.arr[j]);
                ++count;

                if(diff > 0)
                {
                    f64 mpfr_diff = ulp_error_vs_mpfr_exp(x.arr[j], eagle_math.arr[j], mx, mexp);
                    diff = (i64)nearbyint(mpfr_diff);
                    if(diff > 0) { ++count1; }

                    if(diff > 1)
                    {
                        fprintf(stderr, "avx2 input: %a stdlib exp: %a custom exp: %a difference in ulps %ld\n",
                                x.arr[j], std_math[j], eagle_math.arr[j], diff);
                    }
                }
            }
        }
    }

    /* Clean up memory for mpfr */
    mpfr_clear(mx);
    mpfr_clear(mexp);

    fprintf(stdout, "     exp - AVX2   |  %5.2lf%% of cases were 1 ULP off\n", (f64)count1 / (f64)count * 100.0); fflush(stdout);
}

void
test_log_avx2(void)
{
    /* Test special cases */
    Vec256Pun test_x = {0};
    Vec256Pun test_result = {0};
    test_x.arr[0] = EAGLE_NAN;
    test_x.arr[1] = -1.0;
    test_x.arr[2] = 0.0;
    test_x.arr[3] = EAGLE_POS_INF;

    test_result.vec = eagle_avx2_log_pd(test_x.vec);
    PanicIf(!isnan(test_result.arr[0]));
    PanicIf(!isnan(test_result.arr[1]));
    PanicIf(test_result.arr[2] != EAGLE_NEG_INF);
    PanicIf(test_result.arr[3] != EAGLE_POS_INF);

    /* Seed random number generator for reproducible results */
    ElkRandomState ran = elk_random_state_create(11);

    /* Set ranges to focus testing on, make sure each range receives adequate testing. */
    f64 const min = EAGLE_SUBNORM_MIN;  /* Subnormals                  */
    f64 const mid1 = EAGLE_SUBNORM_MAX; /* Subnormal to reduced range. */
    f64 const mid2 = sqrt(2.0) / 2.0;   /* Reduced range.              */
    f64 const mid3 = sqrt(2.0);         /* Reduce range to max double  */
    f64 const max = DBL_MAX;

    i64 count = 0;
    i64 count1 = 0;

    i64 const lows[4]  = {                0, COUNT_TRIALS / 4,     COUNT_TRIALS / 2, 3 * COUNT_TRIALS / 4 };
    i64 const highs[4] = { COUNT_TRIALS / 4, COUNT_TRIALS / 2, 3 * COUNT_TRIALS / 4,     COUNT_TRIALS     };
    f64 const mins[4]  = {  min, mid1, mid2, mid3 };
    f64 const maxs[4]  = { mid1, mid2, mid3,  max };

    /* Set up some reusable memory for mpfr testing. */
    mpfr_t mx, mlog;
    mpfr_init2(mx, 53);
    mpfr_init2(mlog, 200);

    for(size range = 0; range < ECO_ARRAY_SIZE(lows); ++range)
    {
        for(i64 i = lows[range]; i < highs[range]; i += 4)
        {
            Vec256Pun x = {0};
            Vec256Pun eagle_math = {0};

            f64 std_math[4];

            for(i64 j = 0; j < 4; ++j)
            {
                f64 const minr = mins[range];
                f64 const maxr = maxs[range];

                x.arr[j] = minr + elk_random_state_uniform_f64(&ran) * (maxr - minr);
                std_math[j] = log(x.arr[j]);
            }

            eagle_math.vec = eagle_avx2_log_pd(x.vec);

            for(i64 j = 0; j < 4; ++j)
            {
                int64_t diff = f64_ulp_distance(std_math[j], eagle_math.arr[j]);
                ++count;

                if(diff > 0)
                {
                    f64 mpfr_diff = ulp_error_vs_mpfr_log(x.arr[j], eagle_math.arr[j], mx, mlog);
                    diff = (i64)nearbyint(mpfr_diff);
                    if(diff > 0) { ++count1; }

                    if(diff > 1)
                    {
                        fprintf(stderr, "AVX2  input: %a stdlib log: %a custom log: %a difference in ulps %ld\n",
                                x.arr[j], std_math[j], eagle_math.arr[j], diff);
                    }
                }
            }
        }
    }

    /* Clean up memory for mpfr */
    mpfr_clear(mx);
    mpfr_clear(mlog);

    fprintf(stdout, "     log - AVX2   |  %5.2lf%% of cases were 1 ULP off\n", (f64)count1 / (f64)count * 100.0); fflush(stdout);
}

void
test_expm1_avx2(void)
{
    /* Test special cases */
    Vec256Pun test_x = {0};
    Vec256Pun test_result = {0};
    test_x.arr[0] = EAGLE_NAN;
    test_x.arr[1] = EAGLE_POS_INF;
    test_x.arr[2] = max_exp_arg + 1.0;
    test_x.arr[3] = EAGLE_NEG_INF;

    test_result.vec = eagle_avx2_expm1_pd(test_x.vec);
    PanicIf(!isnan(test_result.arr[0]));
    PanicIf(test_result.arr[1] != EAGLE_POS_INF);
    PanicIf(test_result.arr[2] != EAGLE_POS_INF);
    PanicIf(test_result.arr[3] != -1.0);

    test_x.arr[0] = min_exp_arg - 1.0;
    test_result.vec = eagle_avx2_expm1_pd(test_x.vec);
    PanicIf(test_result.arr[0] != -1.0);

    /* Seed random number generator for reproducible results */
    ElkRandomState ran = elk_random_state_create(11);

    /* Set ranges to focus testing on, make sure each range receives adequate testing. */
    f64 min = min_exp_arg;          /* Negative inputs with representable outputs. */
    f64 mid1 = -EAGLE_SUBNORM_MAX;  /* Subnormals.                                 */
    f64 mid2 = EAGLE_SUBNORM_MAX;   /* Positive inputs with representable outputs. */
    f64 max = max_exp_arg;

    i64 count = 0;
    i64 count1 = 0;

    i64 const lows[3]  = {                0,     COUNT_TRIALS / 3, 2 * COUNT_TRIALS / 3 };
    i64 const highs[3] = { COUNT_TRIALS / 3, 2 * COUNT_TRIALS / 3,     COUNT_TRIALS     };
    f64 const mins[3]  = {  min, mid1, mid2 };
    f64 const maxs[3]  = { mid1, mid2,  max };

    /* Set up some reusable memory for mpfr testing. */
    mpfr_t mx, mexp;
    mpfr_init2(mx, 53);
    mpfr_init2(mexp, 200);

    for(size range = 0; range < ECO_ARRAY_SIZE(lows); ++range)
    {
        for(i64 i = lows[range]; i < highs[range]; ++i)
        {
            f64 const minr = mins[range];
            f64 const maxr = maxs[range];

            Vec256Pun x = {0};
            Vec256Pun eagle_math = {0};
            f64 std_math[4] ={0};

            for(i32 j = 0; j < 4; ++j)
            {
                x.arr[j] = minr + elk_random_state_uniform_f64(&ran) * (maxr - minr);
                std_math[j] = expm1(x.arr[j]);
            }

            eagle_math.vec = eagle_avx2_expm1_pd(x.vec);

            for(i32 j = 0; j < 4; ++j)
            {
                i64 diff = f64_ulp_distance(std_math[j], eagle_math.arr[j]);
                ++count;

                if(diff > 0)
                {
                    f64 mpfr_diff = ulp_error_vs_mpfr_expm1(x.arr[j], eagle_math.arr[j], mx, mexp);
                    diff = (i64)nearbyint(mpfr_diff);
                    if(diff > 0) { ++count1; }

                    if(diff > 1)
                    {
                        fprintf(stderr, "avx2 input: %a stdlib expm1: %a custom expm1: %a difference in ulps %ld\n",
                                x.arr[j], std_math[j], eagle_math.arr[j], diff);
                    }
                }
            }
        }
    }

    /* Clean up memory for mpfr */
    mpfr_clear(mx);
    mpfr_clear(mexp);

    fprintf(stdout, "   expm1 - AVX2   |  %5.2lf%% of cases were 1 ULP off\n", (f64)count1 / (f64)count * 100.0); fflush(stdout);
}

void
test_log1p_avx2(void)
{
    /* Test special cases */
    Vec256Pun test_x = {0};
    Vec256Pun test_result = {0};
    test_x.arr[0] = EAGLE_NAN;
    test_x.arr[1] = -1.01;
    test_x.arr[2] = -1.0;
    test_x.arr[3] = EAGLE_POS_INF;

    test_result.vec = eagle_avx2_log1p_pd(test_x.vec);
    PanicIf(!isnan(test_result.arr[0]));
    PanicIf(!isnan(test_result.arr[1]));
    PanicIf(test_result.arr[2] != EAGLE_NEG_INF);
    PanicIf(test_result.arr[3] != EAGLE_POS_INF);

    /* Seed random number generator for reproducible results */
    ElkRandomState ran = elk_random_state_create(11);

    /* Set ranges to focus testing on, make sure each range receives adequate testing. */
    f64 const min = EAGLE_SUBNORM_MIN;  /* Subnormals                  */
    f64 const mid1 = EAGLE_SUBNORM_MAX; /* Subnormal to reduced range. */
    f64 const mid2 = sqrt(2.0) / 2.0;   /* Reduced range.              */
    f64 const mid3 = sqrt(2.0);         /* Reduce range to max double  */
    f64 const max = DBL_MAX;

    i64 count = 0;
    i64 count1 = 0;

    i64 const lows[4]  = {                0, COUNT_TRIALS / 4,     COUNT_TRIALS / 2, 3 * COUNT_TRIALS / 4 };
    i64 const highs[4] = { COUNT_TRIALS / 4, COUNT_TRIALS / 2, 3 * COUNT_TRIALS / 4,     COUNT_TRIALS     };
    f64 const mins[4]  = {  min, mid1, mid2, mid3 };
    f64 const maxs[4]  = { mid1, mid2, mid3,  max };

    /* Set up reusable mpfr variables */
    mpfr_t mx, mlog1p;
    mpfr_init2(mx, 53);
    mpfr_init2(mlog1p, 200);

    for(size range = 0; range < ECO_ARRAY_SIZE(lows); ++range)
    {
        for(i64 i = lows[range]; i < highs[range]; ++i)
        {
            f64 const minr = mins[range];
            f64 const maxr = maxs[range];

            Vec256Pun x = {0};
            Vec256Pun eagle_math = {0};

            f64 std_math[4];

            for(i64 j = 0; j < 4; ++j)
            {
                x.arr[j] = minr + elk_random_state_uniform_f64(&ran) * (maxr - minr);
                std_math[j] = log1p(x.arr[j]);
            }

            eagle_math.vec = eagle_avx2_log1p_pd(x.vec);

            for(i64 j = 0; j < 4; ++j)
            {
                int64_t diff = f64_ulp_distance(std_math[j], eagle_math.arr[j]);
                ++count;

                if(diff > 0) 
                {
                    f64 xi = x.arr[j];
                    f64 mpfr_diff = ulp_error_vs_mpfr_log1p(xi, eagle_math.arr[j], mx, mlog1p);
                    diff = (i64)nearbyint(mpfr_diff);
                    if(diff > 0) { ++count1; }

                    if(diff > 1)
                    {
                        fprintf(stderr, "AVX2  input: %a stdlib log1p: %a custom log1p: %a difference in ulps %ld\n",
                                x.arr[j], std_math[j], eagle_math.arr[j], diff);
                    }
                }
            }
        }
    }

    /* Free up mpfr memory */
    mpfr_clear(mx);
    mpfr_clear(mlog1p);

    fprintf(stdout, "   log1p - AVX2   |  %5.2lf%% of cases were 1 ULP off\n", (f64)count1 / (f64)count * 100.0); fflush(stdout);
}

void
test_log1mexp_avx2(void)
{
    /* Test special cases */
    Vec256Pun test_x = {0};
    Vec256Pun test_result = {0};
    test_x.arr[0] = EAGLE_NAN;
    test_x.arr[1] = -1.0;
    test_x.arr[2] = 0.0;
    test_x.arr[3] = EAGLE_POS_INF;

    test_result.vec = eagle_avx2_log1mexp_pd(test_x.vec);
    PanicIf(!isnan(test_result.arr[0]));
    PanicIf(!isnan(test_result.arr[1]));
    PanicIf(test_result.arr[2] != EAGLE_NEG_INF);
    PanicIf(test_result.arr[3] != 0.0);

    /* Seed random number generator for reproducible results */
    ElkRandomState ran = elk_random_state_create(11);

    /* Set ranges to focus testing on, make sure each range receives adequate testing. */
    f64 const min = EAGLE_SUBNORM_MIN;  /* Subnormals.        */
    f64 const mid1 = EAGLE_SUBNORM_MAX; /* Rest of the range. */
    f64 const max = DBL_MAX;

    i64 count = 0;
    i64 count1 = 0;

    i64 const lows[2]  = {                0, COUNT_TRIALS / 4 };
    i64 const highs[2] = { COUNT_TRIALS / 4, COUNT_TRIALS     };
    f64 const mins[2]  = {  min, mid1 };
    f64 const maxs[2]  = { mid1,  max };

    /* Set up memory and variables for mpfr */
    mpfr_t mx, mt;
    mpfr_init2(mx, 53);
    mpfr_init2(mt, 256);

    for(size range = 0; range < ECO_ARRAY_SIZE(lows); ++range)
    {
        for(i64 i = lows[range]; i < highs[range]; i += 4)
        {
            f64 const minr = mins[range];
            f64 const maxr = maxs[range];

            Vec256Pun x = {0};
            Vec256Pun eagle_math = {0};

            f64 std_math[4];

            for(i64 j = 0; j < 4; ++j)
            {
                x.arr[j] = minr + elk_random_state_uniform_f64(&ran) * (maxr - minr);
                std_math[j] = eagle_log1mexp(x.arr[j]);
            }

            eagle_math.vec = eagle_avx2_log1mexp_pd(x.vec);

            for(i64 j = 0; j < 4; ++j)
            {
                int64_t diff = f64_ulp_distance(std_math[j], eagle_math.arr[j]);
                ++count;

                if(diff > 0) 
                {
                    f64 mpfr_diff = ulp_error_vs_mpfr_log1mexp(x.arr[j], eagle_math.arr[j], mx, mt);
                    diff = (i64)nearbyint(mpfr_diff);
                    if(diff > 0) { ++count1; }

                    if(diff > 1)
                    {
                        fprintf(stderr, "AVX2  input: %a scalar log1mexp: %a custom log1mexp: %a difference in ulps %ld\n",
                                x.arr[j], std_math[j], eagle_math.arr[j], diff);
                    }
                }
            }
        }
    }

    /* Clean up mpfr memory */
    mpfr_clears(mx, mt, (mpfr_ptr)0);

    fprintf(stdout, "log1mexp - AVX2   |  %5.2lf%% of cases were 1 ULP off\n", (f64)count1 / (f64)count * 100.0); fflush(stdout);
}

void
test_log1pexp_avx2(void)
{
    /* Test special cases */
    Vec256Pun test_x = {0};
    Vec256Pun test_result = {0};
    test_x.arr[0] = EAGLE_NAN;
    test_x.arr[1] = EAGLE_NEG_INF;
    test_x.arr[2] = EAGLE_POS_INF;

    test_result.vec = eagle_avx2_log1pexp_pd(test_x.vec);
    PanicIf(!isnan(test_result.arr[0]));
    PanicIf(test_result.arr[1] != 0.0);
    PanicIf(test_result.arr[2] != EAGLE_POS_INF);

    /* Seed random number generator for reproducible results */
    ElkRandomState ran = elk_random_state_create(11);

    /* Set ranges to focus testing on, make sure each range receives adequate testing. */
    f64 const min = -DBL_MAX;             /* Large negatives.     */
    f64 const mid1 = -37.0;               /* Not large negatives. */
    f64 const mid2 = -EAGLE_SUBNORM_MAX;  /* Subnormals.          */
    f64 const mid3 = EAGLE_SUBNORM_MAX;   /* Not large positives. */
    f64 const mid4 = 37.0;                /* Large positives.     */
    f64 const max = DBL_MAX;

    i64 count = 0;
    i64 count1 = 0;

    i64 const lows[5]  = {                0,     COUNT_TRIALS / 5, 2 * COUNT_TRIALS / 5, 3 * COUNT_TRIALS / 5, 4 * COUNT_TRIALS / 5 };
    i64 const highs[5] = { COUNT_TRIALS / 5, 2 * COUNT_TRIALS / 5, 3 * COUNT_TRIALS / 5, 4 * COUNT_TRIALS / 5,     COUNT_TRIALS     };
    f64 const mins[5]  = {  min, mid1, mid2, mid3, mid4 };
    f64 const maxs[5]  = { mid1, mid2, mid3, mid4,  max };

    /* Set up memory and variables for mpfr */
    mpfr_t mx, mt;
    mpfr_init2(mx, 53);
    mpfr_init2(mt, 256);

    for(size range = 0; range < ECO_ARRAY_SIZE(lows); ++range)
    {
        for(i64 i = lows[range]; i < highs[range]; i += 4)
        {
            f64 const minr = mins[range];
            f64 const maxr = maxs[range];

            Vec256Pun x = {0};
            Vec256Pun eagle_math = {0};

            for(i64 j = 0; j < 4; ++j)
            {
                x.arr[j] = minr + elk_random_state_uniform_f64(&ran) * (maxr - minr);
            }

            eagle_math.vec = eagle_avx2_log1pexp_pd(x.vec);

            for(i64 j = 0; j < 4; ++j)
            {
                MpfrError result = ulp_error_vs_mpfr_log1pexp(x.arr[j], eagle_math.arr[j], mx, mt);
                i64 diff = (i64)nearbyint(result.ulps_error);

                ++count;

                if(diff > 0) 
                {
                    ++count1; 

                    if(diff > 1)
                    {
                        fprintf(stderr, "avx2 input: %a mpfr log1pexp: %a custom log1pexp: %a difference in ulps %ld\n",
                                x.arr[j], result.true_value, eagle_math.arr[j], diff);
                    }
                }
            }
        }
    }

    /* Clean up mpfr memory */
    mpfr_clears(mx, mt, (mpfr_ptr)0);

    fprintf(stdout, "log1pexp - AVX2   |  %5.2lf%% of cases were 1 ULP off\n", (f64)count1 / (f64)count * 100.0); fflush(stdout);
}

#endif

#if defined(__AVX512F__) && defined(__AVX512BW__)

typedef union
{
    __m512d vec;
    f64 arr[8];
} Vec512Pun;

void
test_exp_avx512(void)
{
    /* Test special cases */
    Vec512Pun test_x = {0};
    Vec512Pun test_result = {0};
    test_x.arr[0] = EAGLE_NAN;
    test_x.arr[1] = EAGLE_POS_INF;
    test_x.arr[2] = max_exp_arg + 1.0;
    test_x.arr[3] = EAGLE_NEG_INF;
    test_x.arr[4] = min_exp_arg - 1.0;

    test_result.vec = eagle_avx512_exp_pd(test_x.vec);
    PanicIf(!isnan(test_result.arr[0]));
    PanicIf(test_result.arr[1] != EAGLE_POS_INF);
    PanicIf(test_result.arr[2] != EAGLE_POS_INF);
    PanicIf(test_result.arr[3] != 0.0);
    PanicIf(test_result.arr[4] != 0.0);

    /* Seed random number generator for reproducible results */
    ElkRandomState ran = elk_random_state_create(11);

    /* Set ranges to focus testing on, make sure each range receives adequate testing. */
    f64 min = min_exp_arg;          /* Negative inputs with representable outputs. */
    f64 mid1 = -EAGLE_SUBNORM_MAX;  /* Subnormals.                                 */
    f64 mid2 = EAGLE_SUBNORM_MAX;   /* Positive inputs with representable outputs. */
    f64 max = max_exp_arg;

    i64 count = 0;
    i64 count1 = 0;

    i64 const lows[3]  = {                0,     COUNT_TRIALS / 3, 2 * COUNT_TRIALS / 3 };
    i64 const highs[3] = { COUNT_TRIALS / 3, 2 * COUNT_TRIALS / 3,     COUNT_TRIALS     };
    f64 const mins[3]  = {  min, mid1, mid2 };
    f64 const maxs[3]  = { mid1, mid2,  max };

    /* Set up some reusable memory for mpfr testing. */
    mpfr_t mx, mexp;
    mpfr_init2(mx, 53);
    mpfr_init2(mexp, 200);

    for(size range = 0; range < ECO_ARRAY_SIZE(lows); ++range)
    {
        for(i64 i = lows[range]; i < highs[range]; ++i)
        {
            f64 const minr = mins[range];
            f64 const maxr = maxs[range];

            Vec512Pun x = {0};
            Vec512Pun eagle_math = {0};
            f64 std_math[8];

            for(i64 j = 0; j < 8; ++j)
            {
                f64 val = minr + elk_random_state_uniform_f64(&ran) * (maxr - minr);
                x.arr[j] = val;
                std_math[j] = exp(val);
            }

            eagle_math.vec = eagle_avx512_exp_pd(x.vec);

            for(i64 j = 0; j < 8; ++j)
            {
                i64 diff = f64_ulp_distance(std_math[j], eagle_math.arr[j]);
                ++count;

                if(diff > 0)
                {
                    f64 mpfr_diff = ulp_error_vs_mpfr_exp(x.arr[j], eagle_math.arr[j], mx, mexp);
                    diff = (i64)nearbyint(mpfr_diff);
                    if(diff > 0) { ++count1; }

                    if(diff > 1)
                    {
                        fprintf(stderr, "AVX512 input: %a stdlib exp: %a custom exp: %a difference in ulps %ld\n",
                                x.arr[j], std_math[j], eagle_math.arr[j], diff);
                    }
                }
            }
        }
    }

    /* Clean up memory for mpfr */
    mpfr_clear(mx);
    mpfr_clear(mexp);

    fprintf(stdout, "     exp - AVX512 |  %5.2lf%% of cases were 1 ULP off\n", (f64)count1 / (f64)count * 100.0); fflush(stdout);
}

void
test_log_avx512(void)
{
    /* Test special cases */
    Vec512Pun test_x = {0};
    Vec512Pun test_result = {0};
    test_x.arr[0] = EAGLE_NAN;
    test_x.arr[1] = -1.0;
    test_x.arr[2] = 0.0;
    test_x.arr[3] = EAGLE_POS_INF;

    test_result.vec = eagle_avx512_log_pd(test_x.vec);
    PanicIf(!isnan(test_result.arr[0]));
    PanicIf(!isnan(test_result.arr[1]));
    PanicIf(test_result.arr[2] != EAGLE_NEG_INF);
    PanicIf(test_result.arr[3] != EAGLE_POS_INF);

    /* Seed random number generator for reproducible results */
    ElkRandomState ran = elk_random_state_create(11);

    /* Set ranges to focus testing on, make sure each range receives adequate testing. */
    f64 const min = EAGLE_SUBNORM_MIN;  /* Subnormals                  */
    f64 const mid1 = EAGLE_SUBNORM_MAX; /* Subnormal to reduced range. */
    f64 const mid2 = sqrt(2.0) / 2.0;   /* Reduced range.              */
    f64 const mid3 = sqrt(2.0);         /* Reduce range to max double  */
    f64 const max = DBL_MAX;

    i64 count = 0;
    i64 count1 = 0;

    i64 const lows[4]  = {                0, COUNT_TRIALS / 4,     COUNT_TRIALS / 2, 3 * COUNT_TRIALS / 4 };
    i64 const highs[4] = { COUNT_TRIALS / 4, COUNT_TRIALS / 2, 3 * COUNT_TRIALS / 4,     COUNT_TRIALS     };
    f64 const mins[4]  = {  min, mid1, mid2, mid3 };
    f64 const maxs[4]  = { mid1, mid2, mid3,  max };

    /* Set up some reusable memory for mpfr testing. */
    mpfr_t mx, mlog;
    mpfr_init2(mx, 53);
    mpfr_init2(mlog, 200);

    for(size range = 0; range < ECO_ARRAY_SIZE(lows); ++range)
    {
        for(i64 i = lows[range]; i < highs[range]; i += 8)
        {
            Vec512Pun x = {0};
            Vec512Pun eagle_math = {0};

            f64 std_math[8];

            for(i64 j = 0; j < 8; ++j)
            {
                f64 const minr = mins[range];
                f64 const maxr = maxs[range];

                x.arr[j] = minr + elk_random_state_uniform_f64(&ran) * (maxr - minr);
                std_math[j] = log(x.arr[j]);
            }

            eagle_math.vec = eagle_avx512_log_pd(x.vec);

            for(i64 j = 0; j < 8; ++j)
            {
                i64 diff = f64_ulp_distance(std_math[j], eagle_math.arr[j]);
                ++count;

                if(diff > 0)
                {
                    f64 mpfr_diff = ulp_error_vs_mpfr_log(x.arr[j], eagle_math.arr[j], mx, mlog);
                    diff = (i64)nearbyint(mpfr_diff);
                    if(diff > 0) { ++count1; }

                    if(diff > 1)
                    {
                        fprintf(stderr, "AVX512 input: %a stdlib log: %a custom log: %a difference in ulps %ld\n",
                                x.arr[j], std_math[j], eagle_math.arr[j], diff);
                    }
                }
            }
        }
    }

    /* Clean up memory for mpfr */
    mpfr_clear(mx);
    mpfr_clear(mlog);

    fprintf(stdout, "     log - AVX512 |  %5.2lf%% of cases were 1 ULP off\n", (f64)count1 / (f64)count * 100.0); fflush(stdout);
}

void
test_expm1_avx512(void)
{
    /* Test special cases */
    Vec512Pun test_x = {0};
    Vec512Pun test_result = {0};
    test_x.arr[0] = EAGLE_NAN;
    test_x.arr[1] = EAGLE_POS_INF;
    test_x.arr[2] = max_exp_arg + 1.0;
    test_x.arr[3] = EAGLE_NEG_INF;
    test_x.arr[4] = min_exp_arg - 1.0;

    test_result.vec = eagle_avx512_expm1_pd(test_x.vec);
    PanicIf(!isnan(test_result.arr[0]));
    PanicIf(test_result.arr[1] != EAGLE_POS_INF);
    PanicIf(test_result.arr[2] != EAGLE_POS_INF);
    PanicIf(test_result.arr[3] != -1.0);
    PanicIf(test_result.arr[4] != -1.0);

    /* Seed random number generator for reproducible results */
    ElkRandomState ran = elk_random_state_create(11);

    /* Set ranges to focus testing on, make sure each range receives adequate testing. */
    f64 min = min_exp_arg;          /* Negative inputs with representable outputs. */
    f64 mid1 = -EAGLE_SUBNORM_MAX;  /* Subnormals.                                 */
    f64 mid2 = EAGLE_SUBNORM_MAX;   /* Positive inputs with representable outputs. */
    f64 max = max_exp_arg;

    i64 count = 0;
    i64 count1 = 0;

    i64 const lows[3]  = {                0,     COUNT_TRIALS / 3, 2 * COUNT_TRIALS / 3 };
    i64 const highs[3] = { COUNT_TRIALS / 3, 2 * COUNT_TRIALS / 3,     COUNT_TRIALS     };
    f64 const mins[3]  = {  min, mid1, mid2 };
    f64 const maxs[3]  = { mid1, mid2,  max };

    /* Set up some reusable memory for mpfr testing. */
    mpfr_t mx, mexp;
    mpfr_init2(mx, 53);
    mpfr_init2(mexp, 200);

    for(size range = 0; range < ECO_ARRAY_SIZE(lows); ++range)
    {
        for(i64 i = lows[range]; i < highs[range]; ++i)
        {
            f64 const minr = mins[range];
            f64 const maxr = maxs[range];

            Vec512Pun x = {0};
            Vec512Pun eagle_math = {0};
            f64 std_math[8];

            for(i64 j = 0; j < 8; ++j)
            {
                f64 val = minr + elk_random_state_uniform_f64(&ran) * (maxr - minr);
                x.arr[j] = val;
                std_math[j] = expm1(val);
            }

            eagle_math.vec = eagle_avx512_expm1_pd(x.vec);

            for(i64 j = 0; j < 8; ++j)
            {
                i64 diff = f64_ulp_distance(std_math[j], eagle_math.arr[j]);
                ++count;

                if(diff > 0)
                {
                    f64 mpfr_diff = ulp_error_vs_mpfr_expm1(x.arr[j], eagle_math.arr[j], mx, mexp);
                    diff = (i64)nearbyint(mpfr_diff);
                    if(diff > 0) { ++count1; }

                    if(diff > 1)
                    {
                        fprintf(stderr, "AVX512 input: %a stdlib expm1: %a custom expm1: %a difference in ulps %ld\n",
                                x.arr[j], std_math[j], eagle_math.arr[j], diff);
                    }
                }
            }
        }
    }

    /* Clean up memory for mpfr */
    mpfr_clear(mx);
    mpfr_clear(mexp);

    fprintf(stdout, "   expm1 - AVX512 |  %5.2lf%% of cases were 1 ULP off\n", (f64)count1 / (f64)count * 100.0); fflush(stdout);
}

void
test_log1p_avx512(void)
{
    /* Test special cases */
    Vec512Pun test_x = {0};
    Vec512Pun test_result = {0};
    test_x.arr[0] = EAGLE_NAN;
    test_x.arr[1] = -1.01;
    test_x.arr[2] = -1.0;
    test_x.arr[3] = EAGLE_POS_INF;

    test_result.vec = eagle_avx512_log1p_pd(test_x.vec);
    PanicIf(!isnan(test_result.arr[0]));
    PanicIf(!isnan(test_result.arr[1]));
    PanicIf(test_result.arr[2] != EAGLE_NEG_INF);
    PanicIf(test_result.arr[3] != EAGLE_POS_INF);

    /* Seed random number generator for reproducible results */
    ElkRandomState ran = elk_random_state_create(11);

    /* Set ranges to focus testing on, make sure each range receives adequate testing. */
    f64 const min = EAGLE_SUBNORM_MIN;  /* Subnormals                  */
    f64 const mid1 = EAGLE_SUBNORM_MAX; /* Subnormal to reduced range. */
    f64 const mid2 = sqrt(2.0) / 2.0;   /* Reduced range.              */
    f64 const mid3 = sqrt(2.0);         /* Reduce range to max double  */
    f64 const max = DBL_MAX;

    i64 count = 0;
    i64 count1 = 0;

    i64 const lows[4]  = {                0, COUNT_TRIALS / 4,     COUNT_TRIALS / 2, 3 * COUNT_TRIALS / 4 };
    i64 const highs[4] = { COUNT_TRIALS / 4, COUNT_TRIALS / 2, 3 * COUNT_TRIALS / 4,     COUNT_TRIALS     };
    f64 const mins[4]  = {  min, mid1, mid2, mid3 };
    f64 const maxs[4]  = { mid1, mid2, mid3,  max };

    /* Set up reusable mpfr variables */
    mpfr_t mx, mlog1p;
    mpfr_init2(mx, 53);
    mpfr_init2(mlog1p, 200);

    for(size range = 0; range < ECO_ARRAY_SIZE(lows); ++range)
    {
        for(i64 i = lows[range]; i < highs[range]; ++i)
        {
            f64 const minr = mins[range];
            f64 const maxr = maxs[range];

            Vec512Pun x = {0};
            Vec512Pun eagle_math = {0};

            f64 std_math[8];

            for(i64 j = 0; j < 8; ++j)
            {
                x.arr[j] = minr + elk_random_state_uniform_f64(&ran) * (maxr - minr);
                std_math[j] = log1p(x.arr[j]);
            }

            eagle_math.vec = eagle_avx512_log1p_pd(x.vec);

            for(i64 j = 0; j < 8; ++j)
            {
                i64 diff = f64_ulp_distance(std_math[j], eagle_math.arr[j]);
                ++count;

                if(diff > 0)
                {
                    f64 xi = x.arr[j];
                    f64 mpfr_diff = ulp_error_vs_mpfr_log1p(xi, eagle_math.arr[j], mx, mlog1p);
                    diff = (i64)nearbyint(mpfr_diff);
                    if(diff > 0) { ++count1; }

                    if(diff > 1)
                    {
                        fprintf(stderr, "AVX512 input: %a stdlib log1p: %a custom log1p: %a difference in ulps %ld\n",
                                x.arr[j], std_math[j], eagle_math.arr[j], diff);
                    }
                }
            }
        }
    }

    /* Free up mpfr memory */
    mpfr_clear(mx);
    mpfr_clear(mlog1p);

    fprintf(stdout, "   log1p - AVX512 |  %5.2lf%% of cases were 1 ULP off\n", (f64)count1 / (f64)count * 100.0); fflush(stdout);
}

void
test_log1mexp_avx512(void)
{
    /* Test special cases */
    Vec512Pun test_x = {0};
    Vec512Pun test_result = {0};
    test_x.arr[0] = EAGLE_NAN;
    test_x.arr[1] = -1.0;
    test_x.arr[2] = 0.0;
    test_x.arr[3] = EAGLE_POS_INF;

    test_result.vec = eagle_avx512_log1mexp_pd(test_x.vec);
    PanicIf(!isnan(test_result.arr[0]));
    PanicIf(!isnan(test_result.arr[1]));
    PanicIf(test_result.arr[2] != EAGLE_NEG_INF);
    PanicIf(test_result.arr[3] != 0.0);

    /* Seed random number generator for reproducible results */
    ElkRandomState ran = elk_random_state_create(11);

    /* Set ranges to focus testing on, make sure each range receives adequate testing. */
    f64 const min = EAGLE_SUBNORM_MIN;  /* Subnormals.        */
    f64 const mid1 = EAGLE_SUBNORM_MAX; /* Rest of the range. */
    f64 const max = DBL_MAX;

    i64 count = 0;
    i64 count1 = 0;

    i64 const lows[2]  = {                0, COUNT_TRIALS / 4 };
    i64 const highs[2] = { COUNT_TRIALS / 4, COUNT_TRIALS     };
    f64 const mins[2]  = {  min, mid1 };
    f64 const maxs[2]  = { mid1,  max };

    /* Set up memory and variables for mpfr */
    mpfr_t mx, mt;
    mpfr_init2(mx, 53);
    mpfr_init2(mt, 256);

    for(size range = 0; range < ECO_ARRAY_SIZE(lows); ++range)
    {
        for(i64 i = lows[range]; i < highs[range]; ++i)
        {
            f64 const minr = mins[range];
            f64 const maxr = maxs[range];

            Vec512Pun x = {0};
            Vec512Pun eagle_math = {0};

            f64 std_math[8];

            for(i64 j = 0; j < 8; ++j)
            {
                x.arr[j] = minr + elk_random_state_uniform_f64(&ran) * (maxr - minr);
                std_math[j] = eagle_log1mexp(x.arr[j]);
            }

            eagle_math.vec = eagle_avx512_log1mexp_pd(x.vec);

            for(i64 j = 0; j < 8; ++j)
            {
                i64 diff = f64_ulp_distance(std_math[j], eagle_math.arr[j]);
                ++count;

                if(diff > 0) 
                {
                    f64 mpfr_diff = ulp_error_vs_mpfr_log1mexp(x.arr[j], eagle_math.arr[j], mx, mt);
                    diff = (i64)nearbyint(mpfr_diff);
                    if(diff > 0) { ++count1; }

                    if(diff > 1)
                    {
                        fprintf(stderr, "AVX512  input: %a scalar log1mexp: %a custom log1mexp: %a difference in ulps %ld\n",
                                x.arr[j], std_math[j], eagle_math.arr[j], diff);
                    }
                }
            }
        }
    }

    /* Clean up mpfr memory */
    mpfr_clears(mx, mt, (mpfr_ptr)0);

    fprintf(stdout, "log1mexp - AVX512 |  %5.2lf%% of cases were 1 ULP off\n", (f64)count1 / (f64)count * 100.0); fflush(stdout);
}

void
test_log1pexp_avx512(void)
{
    /* Test special cases */
    Vec512Pun test_x = {0};
    Vec512Pun test_result = {0};
    test_x.arr[0] = EAGLE_NAN;
    test_x.arr[1] = EAGLE_NEG_INF;
    test_x.arr[2] = EAGLE_POS_INF;

    test_result.vec = eagle_avx512_log1pexp_pd(test_x.vec);
    PanicIf(!isnan(test_result.arr[0]));
    PanicIf(test_result.arr[1] != 0.0);
    PanicIf(test_result.arr[2] != EAGLE_POS_INF);

    /* Seed random number generator for reproducible results */
    ElkRandomState ran = elk_random_state_create(11);

    /* Set ranges to focus testing on, make sure each range receives adequate testing. */
    f64 const min = -DBL_MAX;             /* Large negatives.     */
    f64 const mid1 = -37.0;               /* Not large negatives. */
    f64 const mid2 = -EAGLE_SUBNORM_MAX;  /* Subnormals.          */
    f64 const mid3 = EAGLE_SUBNORM_MAX;   /* Not large positives. */
    f64 const mid4 = 37.0;                /* Large positives.     */
    f64 const max = DBL_MAX;

    i64 count = 0;
    i64 count1 = 0;

    i64 const lows[5]  = {                0,     COUNT_TRIALS / 5, 2 * COUNT_TRIALS / 5, 3 * COUNT_TRIALS / 5, 4 * COUNT_TRIALS / 5 };
    i64 const highs[5] = { COUNT_TRIALS / 5, 2 * COUNT_TRIALS / 5, 3 * COUNT_TRIALS / 5, 4 * COUNT_TRIALS / 5,     COUNT_TRIALS     };
    f64 const mins[5]  = {  min, mid1, mid2, mid3, mid4 };
    f64 const maxs[5]  = { mid1, mid2, mid3, mid4,  max };

    /* Set up memory and variables for mpfr */
    mpfr_t mx, mt;
    mpfr_init2(mx, 53);
    mpfr_init2(mt, 256);

    for(size range = 0; range < ECO_ARRAY_SIZE(lows); ++range)
    {
        for(i64 i = lows[range]; i < highs[range]; i += 8)
        {
            f64 const minr = mins[range];
            f64 const maxr = maxs[range];

            Vec512Pun x = {0};
            Vec512Pun eagle_math = {0};

            for(i64 j = 0; j < 8; ++j)
            {
                x.arr[j] = minr + elk_random_state_uniform_f64(&ran) * (maxr - minr);
            }

            eagle_math.vec = eagle_avx512_log1pexp_pd(x.vec);

            for(i64 j = 0; j < 8; ++j)
            {
                MpfrError result = ulp_error_vs_mpfr_log1pexp(x.arr[j], eagle_math.arr[j], mx, mt);
                i64 diff = (i64)nearbyint(result.ulps_error);

                ++count;

                if(diff > 0) 
                {
                    ++count1; 

                    if(diff > 1)
                    {
                        fprintf(stderr, "avx512 input: %e mpfr log1pexp: %e custom log1pexp: %e difference in ulps %ld\n",
                                x.arr[j], result.true_value, eagle_math.arr[j], diff);
                    }
                }
            }
        }
    }

    /* Clean up mpfr memory */
    mpfr_clears(mx, mt, (mpfr_ptr)0);

    fprintf(stdout, "log1pexp - AVX512 |  %5.2lf%% of cases were 1 ULP off\n", (f64)count1 / (f64)count * 100.0); fflush(stdout);
}

#endif

typedef void (*TestFunction)(void);

typedef struct
{
    TestFunction func;
    CoyBatchCompletion *bc;
} ThreadData;


static inline void
test_runner(void *data)
{
    ThreadData *td = data;
    td->func();
    coy_batch_completion_task_done(td->bc);
}

static inline void
add_test(PakArrayLedger *ledger, ThreadData *tds, CoyFuture *futures, CoyBatchCompletion *bc, TestFunction fun)
{
    PanicIf(pak_array_ledger_full(ledger));

    size idx = pak_array_ledger_push_back_index(ledger);

    tds[idx].func = fun;
    tds[idx].bc = bc;
    futures[idx] = coy_future_create(test_runner, &tds[idx]);
    coy_batch_completion_task_submit(bc, &futures[idx]);
}

#define ADD_TEST(test_fun) add_test(&ledger, tds, futures, &bc, test_fun)

int
main(int argc, char *argv[])
{
#define MAX_TEST_FUNCS 60

    /* Set up the thread pool, thread datas, etc. */
    CoyThreadPool pool_ = {0};
    CoyThreadPool *pool = &pool_;
    i32 n_threads = coy_cpu_count() / 2 - 1;
    n_threads = n_threads < 1 ? 1 : n_threads;
    coy_threadpool_initialize(pool, n_threads);

    printf("Using %d threads for running tests.\n\n", n_threads);

    PakArrayLedger ledger = pak_array_ledger_create(MAX_TEST_FUNCS);
    ThreadData tds[MAX_TEST_FUNCS] = {0};
    CoyFuture futures[MAX_TEST_FUNCS] = {0};
    CoyBatchCompletion bc = {0};
    coy_batch_completion_init(&bc, pool);

#if 1

    ADD_TEST(test_exp_scalar);
    ADD_TEST(test_log_scalar);
    ADD_TEST(test_expm1_scalar);
    ADD_TEST(test_log1p_scalar);
    ADD_TEST(test_log1mexp_scalar);
    ADD_TEST(test_log1pexp_scalar);

#endif

#if 1 && defined(__AVX2__ ) 

    ADD_TEST(test_exp_avx2);
    ADD_TEST(test_log_avx2);
    ADD_TEST(test_expm1_avx2);
    ADD_TEST(test_log1p_avx2);
    ADD_TEST(test_log1mexp_avx2);
    ADD_TEST(test_log1pexp_avx2);

#endif

#if 1 && defined(__AVX512F__) && defined(__AVX512BW__)

    ADD_TEST(test_exp_avx512);
    ADD_TEST(test_log_avx512);
    ADD_TEST(test_expm1_avx512);
    ADD_TEST(test_log1p_avx512);
    ADD_TEST(test_log1mexp_avx512);
    ADD_TEST(test_log1pexp_avx512);

#endif

    coy_batch_completion_wait(&bc);
    coy_batch_completion_destroy(&bc);
    coy_threadpool_destroy(pool);

    return EXIT_SUCCESS;

#undef MAX_TEST_FUNCS
}

