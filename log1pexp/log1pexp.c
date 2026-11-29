#include "../tests/eagle_test.h"

/* log(1.0 + exp(x)) */

static inline f64
eagle_log1pexp(f64 x)
{

#if 0 /* I don't need these because the other branches below cover it. */
    if(eagle_isnan(x)) { return EAGLE_NAN; }
    if(x == EAGLE_POS_INF) { return EAGLE_POS_INF; }
#endif
    if(x == EAGLE_NEG_INF) { return 0.0; }

    f64 const THR = 37.0;

    b32 const pos = (x > 0.0);
    f64 const u = pos ? -x : x;
    f64 const addend = pos ? x : 0.0;

    f64 const u_eval = (x > THR) ? -THR : u;
    f64 const tail = (x > THR) ? 0.0 : eagle_log1p(2.0 + eagle_expm1(u_eval));

    f64 const out = addend + tail;

    return out;
}

#ifdef __AVX2__

static inline __m256d
eagle_avx2_log1pexp_pd(__m256d x)
{
    __m256d const zero = _mm256_set1_pd(0.0);
    __m256d const THR = _mm256_set1_pd(37.0);

    __m256d nan_mask = _mm256_cmp_pd(x, x, _CMP_EQ_OQ);
    __m256d final = _mm256_set1_pd(EAGLE_NAN);

    __m256d const neg_inf_mask = _mm256_cmp_pd(x, _mm256_set1_pd(EAGLE_NEG_INF), _CMP_EQ_OQ);
    final = _mm256_blendv_pd(final, zero, neg_inf_mask);
    __m256d not_real_mask = _mm256_or_pd(nan_mask, neg_inf_mask);

    __m256d const pos_inf_mask = _mm256_cmp_pd(x, _mm256_set1_pd(EAGLE_POS_INF), _CMP_EQ_OQ);
    final = _mm256_blendv_pd(final, _mm256_set1_pd(EAGLE_POS_INF), pos_inf_mask);
    not_real_mask = _mm256_or_pd(not_real_mask, pos_inf_mask);

    __m256d const pos_mask = _mm256_cmp_pd(x, zero, _CMP_GT_OQ);
    __m256d const u = _mm256_blendv_pd(x, eagle_avx2_negate_pd(x), pos_mask);
    __m256d const addend = _mm256_blendv_pd(zero, x, pos_mask);

    __m256d const thr_mask =  _mm256_cmp_pd(x, THR, _CMP_GT_OQ);
    __m256d const u_eval = _mm256_blendv_pd(u, eagle_avx2_negate_pd(THR), thr_mask);
    __m256d const tail = _mm256_blendv_pd(eagle_avx2_log1p_pd(_mm256_add_pd(_mm256_set1_pd(2.0), eagle_avx2_expm1_pd(u_eval))), zero, thr_mask);
    
    final = _mm256_blendv_pd(_mm256_add_pd(addend, tail), final, not_real_mask);

    return final;
}

#endif

#if ELK_AVX_512

static inline __m512d
eagle_avx512_log1pexp_pd(__m512d x)
{
    __m512d const zero = _mm512_set1_pd(0.0);
    __m512d const THR = _mm512_set1_pd(37.0);

    __mmask8 nan_mask = _mm512_cmp_pd_mask(x, x, _CMP_EQ_OQ);
    __m512d final = _mm512_set1_pd(EAGLE_NAN);

    __mmask8 const neg_inf_mask = _mm512_cmp_pd_mask(x, _mm512_set1_pd(EAGLE_NEG_INF), _CMP_EQ_OQ);
    final = _mm512_mask_blend_pd(neg_inf_mask, final, zero);

    __mmask8 const pos_inf_mask = _mm512_cmp_pd_mask(x, _mm512_set1_pd(EAGLE_POS_INF), _CMP_EQ_OQ);
    final = _mm512_mask_blend_pd(pos_inf_mask, final, _mm512_set1_pd(EAGLE_POS_INF));

    __mmask8 const not_real_mask = nan_mask | neg_inf_mask | pos_inf_mask;

    __mmask8 const pos_mask = _mm512_cmp_pd_mask(x, zero, _CMP_GT_OQ);
    __m512d const u = _mm512_mask_blend_pd(pos_mask, x, eagle_avx512_negate_pd(x));
    __m512d const addend = _mm512_mask_blend_pd(pos_mask, zero, x);

    __mmask8 const thr_mask =  _mm512_cmp_pd_mask(x, THR, _CMP_GT_OQ);
    __m512d const u_eval = _mm512_mask_blend_pd(thr_mask, u, eagle_avx512_negate_pd(THR));
    __m512d const tail = _mm512_mask_blend_pd(thr_mask, eagle_avx512_log1p_pd(_mm512_add_pd(_mm512_set1_pd(2.0), eagle_avx512_expm1_pd(u_eval))), zero);
    
    final = _mm512_mask_blend_pd(not_real_mask, _mm512_add_pd(addend, tail), final);

    return final;
}

#endif 

