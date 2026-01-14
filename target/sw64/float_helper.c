#include "qemu/osdep.h"
#include "cpu.h"
#include "exec/exec-all.h"
#include "exec/helper-proto.h"
#include "fpu/softfloat.h"
#include "qemu/cpu-float.h"

static inline uint32_t extractFloat16Frac(float16 a)
{
    return float16_val(a) & 0x3ff;
}

/*----------------------------------------------------------------------------
| Returns the exponent bits of the half-precision floating-point value `a'.
*----------------------------------------------------------------------------*/

static inline int extractFloat16Exp(float16 a)
{
    return (float16_val(a) >> 10) & 0x1f;
}

/*----------------------------------------------------------------------------
| Returns the sign bit of the single-precision floating-point value `a'.
*----------------------------------------------------------------------------*/

static inline uint8_t extractFloat16Sign(float16 a)
{
    return float16_val(a) >> 15;
}

#define FP_STATUS (env->fp_status)

#define INT64_MAXNUM  0x7fffffffffffffffULL
#define UINT64_MAXNUM 0xffffffffffffffffULL
#define INT64_MINNUM  0x8000000000000000ULL
#define INT32_MAXNUM  0x7fffffffULL
#define UINT32_MAXNUM 0xffffffffULL
#define INT32_MINNUM  0xffffffff80000000ULL
#define FINT32_MAXNUM  0x47ffffffe0000000ULL

#define CONVERT_BIT(X, SRC, DST) \
    (SRC > DST ? (X) / (SRC / DST) & (DST) : ((X)&SRC) * (DST / SRC))

static uint64_t soft_to_fpcr_error(CPUSW64State *env)
{
    uint8_t exc = get_float_exception_flags(&FP_STATUS);
    uint64_t ret = 0;

    if (unlikely(exc)) {
        set_float_exception_flags(0, &FP_STATUS);
        ret |= CONVERT_BIT(exc, float_flag_invalid, FPCR_INV);
        ret |= CONVERT_BIT(exc, float_flag_divbyzero, FPCR_DZE);
        ret |= CONVERT_BIT(exc, float_flag_overflow, FPCR_OVF);
        ret |= CONVERT_BIT(exc, float_flag_underflow, FPCR_UNF);
        ret |= CONVERT_BIT(exc, float_flag_inexact, FPCR_INE);
        ret |= CONVERT_BIT(exc, float_flag_input_denormal, FPCR_DNO);
        ret |= CONVERT_BIT(exc, float_flag_output_denormal, FPCR_DNO);
    }
    return ret;
}

static inline uint64_t float32_to_s_int(uint32_t fi)
{
    uint32_t frac = fi & 0x7fffff;
    uint32_t sign = (fi >> 31) & 1;
    uint32_t exp_msb = (fi >> 30) & 1;
    uint32_t exp_low = (fi >> 23) & 0x7f;
    uint32_t exp;

    exp = (exp_msb << 10) | exp_low;
    if (exp_msb) {
        if (exp_low == 0x7f) {
            exp = 0x7ff;
        }
    } else {
        if (exp_low != 0x00) {
            exp |= 0x380;
        }
    }

    return (((uint64_t)sign << 63) | ((uint64_t)exp << 52) |
            ((uint64_t)frac << 29));
}

static inline uint64_t float32_to_s(float32 fa)
{
    CPU_FloatU a;
    a.f = fa;
    return float32_to_s_int(a.l);
}
static inline uint32_t s_to_float32_int(uint64_t a)
{
    return ((a >> 32) & 0xc0000000) | ((a >> 29) & 0x3fffffff);
}

static inline float32 s_to_float32(uint64_t a)
{
    CPU_FloatU r;
    r.l = s_to_float32_int(a);
    return r.f;
}

uint32_t helper_s_to_memory(uint64_t a)
{
    return s_to_float32(a);
}

uint64_t helper_memory_to_s(uint32_t a)
{
    return float32_to_s(a);
}

uint64_t helper_fcvtls(CPUSW64State *env, uint64_t a)
{
    float32 fr = int64_to_float32(a, &FP_STATUS);
    env->error_code = soft_to_fpcr_error(env);
    return float32_to_s(fr);
}

uint64_t helper_cmovws(CPUSW64State *env, uint64_t a)
{
    float32 fr = int32_to_float32(a, &FP_STATUS);
    env->error_code = soft_to_fpcr_error(env);
    return float32_to_s(fr);
}

uint64_t helper_cmovls(CPUSW64State *env, uint64_t a)
{
    float32 fr = int64_to_float32(a, &FP_STATUS);
    env->error_code = soft_to_fpcr_error(env);
    return float32_to_s(fr);
}

uint64_t helper_cmovwd(CPUSW64State *env, uint64_t a)
{
    float64 fr = int32_to_float64(a, &FP_STATUS);
    env->error_code = soft_to_fpcr_error(env);
    return (uint64_t)fr;
}

uint64_t helper_cmovld(CPUSW64State *env, uint64_t a)
{
    float64 fr = int64_to_float64(a, &FP_STATUS);
    env->error_code = soft_to_fpcr_error(env);
    return (uint64_t)fr;
}

uint64_t helper_cmovuws(CPUSW64State *env, uint64_t a)
{
    float32 fr = uint32_to_float32(a, &FP_STATUS);
    env->error_code = soft_to_fpcr_error(env);
    return float32_to_s(fr);
}

uint64_t helper_cmovuls(CPUSW64State *env, uint64_t a)
{
    float32 fr = uint64_to_float32(a, &FP_STATUS);
    env->error_code = soft_to_fpcr_error(env);
    return float32_to_s(fr);
}

uint64_t helper_cmovuwd(CPUSW64State *env, uint64_t a)
{
    float64 fr = uint32_to_float64(a, &FP_STATUS);
    env->error_code = soft_to_fpcr_error(env);
    return (uint64_t)fr;
}

uint64_t helper_cmovuld(CPUSW64State *env, uint64_t a)
{
    float64 fr = uint64_to_float64(a, &FP_STATUS);
    env->error_code = soft_to_fpcr_error(env);
    return (uint64_t)fr;
}

uint64_t helper_fcvtld(CPUSW64State *env, uint64_t a)
{
    float64 fr = int64_to_float64(a, &FP_STATUS);
    env->error_code = soft_to_fpcr_error(env);
    return (uint64_t)fr;
}

static uint64_t do_round(CPUSW64State *env, uint64_t val, uint64_t round,
                                       uint32_t sign, uint64_t roundmode)
{
    env->error_code |= FPCR_INE;
    switch (roundmode) {
    case float_round_nearest_even:
        if (round == (1ull << 63)) {
            /* Fraction is exactly 0.5; round to even.  */
            val += (val & 1);
        } else if (round > (1ull << 63)) {
            val += 1;
        }
        break;
    case float_round_to_zero:
        break;
    case float_round_up:
        val += 1 - sign;
        break;
    case float_round_down:
        val += sign;
        break;
    }
    if (sign) {
        val = -val;
    }
    return val;
}

static uint64_t do_exp_zero(CPUSW64State *env, uint64_t frac,
                           uint32_t sign, uint64_t roundmode, bool IsSigned)
{
    if (unlikely(frac != 0) && !env->fp_status.flush_inputs_to_zero) {
        if (IsSigned) {
            env->error_code = FPCR_DNO | FPCR_INE;
            if ((sign == 1) && (roundmode == float_round_down)) {
                return -1;
            } else if ((sign == 0) && (roundmode == float_round_up)) {
                return 1;
            } else {
                return 0;
            }
        } else {
            if (sign) {
                env->error_code = FPCR_INE | FPCR_IOV;
                return 0;
            } else {
                env->error_code = FPCR_DNO | FPCR_INE;
            if (roundmode == float_round_up) {
                    return 1;
                }
            }
        }
    }
    return 0;
}

static uint64_t sw64_float64_to_int64(CPUSW64State *env, uint64_t a,
                                 uint64_t roundmode, bool IsSigned)
{
    uint64_t frac, ret = 0;
    uint32_t exp, sign;
    int shift;

    sign = a >> 63;
    exp = (uint32_t)(a >> 52) & 0x7ff;
    frac = a & 0xfffffffffffffull;

    if (exp == 0) {
        return do_exp_zero(env, frac, sign, roundmode, IsSigned);
    } else if (exp == 0x7ff) {
        env->error_code = FPCR_INV;
        if (frac == 0) {
            if (sign) {
                ret = IsSigned ? INT64_MINNUM : 0;
            } else {
                ret = IsSigned ? INT64_MAXNUM : UINT64_MAXNUM;
            }
            return ret;
        }
        return 0;
    } else {
        if (sign && !IsSigned) {
            env->error_code = FPCR_INE | FPCR_IOV;
            return 0;
        }
        /* Restore implicit bit.  */
        frac |= 0x10000000000000ull;

        shift = exp - 1023;
        if (shift >= 52) {
            /* In this case the number is so large that we must shift
               the fraction left.  There is no rounding to do.  */
            if ((IsSigned && shift < 63) || (!IsSigned && shift < 64)) {
                ret = frac << (shift - 52);
            } else {
                /* Check for overflow.  Note the special case of -0x1p63.  */
                if (IsSigned && a == 0xC3E0000000000000ull) {
                    return INT64_MINNUM;
                }
                env->error_code = FPCR_IOV | FPCR_INE;
                if (!IsSigned) {
                    return UINT64_MAXNUM;
                }
                if (sign) {
                    return INT64_MINNUM;
                } else {
                    return INT64_MAXNUM;
                }
           }
        } else {
            uint64_t round;

            /* In this case the number is smaller than the fraction as
               represented by the 52 bit number.  Here we must think
               about rounding the result.  Handle this by shifting the
               fractional part of the number into the high bits of ROUND.
               This will let us efficiently handle round-to-nearest.  */
            shift = 52 - shift;
            if (shift < 63) {
                ret = frac >> shift;
                round = frac << (64 - shift);
            } else {
            /* The exponent is so small we shift out everything.
                   Leave a sticky bit for proper rounding below.  */
                round = 1;
            }

            if (round) {
                ret = do_round(env, ret, round, sign, roundmode);
                if (IsSigned) {
                    if (!sign && ret == INT64_MINNUM) {
                        env->error_code |= FPCR_IOV;
                        ret = INT64_MAXNUM;
                    }
                }
            }
        }
    }
    return ret;
}

static uint64_t sw64_float64_to_int32(CPUSW64State *env, uint64_t a,
                                 uint64_t roundmode, bool IsSigned)
{
    uint64_t frac, ret = 0;
    uint32_t exp, sign;
    int shift;

    sign = a >> 63;
    exp = (uint32_t)(a >> 52) & 0x7ff;
    frac = a & 0xfffffffffffffull;

    if (exp == 0) {
        return do_exp_zero(env, frac, sign, roundmode, IsSigned);
    } else if (exp == 0x7ff) {
        env->error_code = FPCR_INV;
        if (frac == 0) {
            if (sign) {
                ret = IsSigned ? INT32_MINNUM : 0;
            } else {
                ret = IsSigned ? INT32_MAXNUM : UINT32_MAXNUM;
            }
            return ret;
        }
        return 0;
    } else {
        if (sign && !IsSigned) {
            env->error_code = FPCR_INE | FPCR_IOV;
            return 0;
        }
        /* Restore implicit bit.  */
        frac |= 0x10000000000000ull;

        shift = exp - 1023;
        if (shift >= 31) {
            if (IsSigned && a == 0xC1E0000000000000ull) {
                return INT32_MINNUM;
            }
            env->error_code = FPCR_IOV | FPCR_INE;
            if (!IsSigned) {
                return UINT32_MAXNUM;
            }
            if (sign) {
                return INT32_MINNUM;
            } else {
                return INT32_MAXNUM;
            }
        } else {
            uint64_t round;
            shift = 52 - shift;
            if (shift < 63) {
                ret = frac >> shift;
                round = frac << (64 - shift);
            } else {
                round = 1;
            }

            if (round) {
                ret = do_round(env, ret, round, sign, roundmode);
                if (IsSigned) {
                    if (!sign && ret == 0x80000000ull) {
                        env->error_code |= FPCR_IOV;
                        ret = INT32_MAXNUM;
                    }
                } else {
                    if (ret == 0x100000000ull) {
                        env->error_code |= FPCR_IOV;
                        ret = UINT32_MAXNUM;
                    }
                }
            }
        }
    }
    return ret;
}

uint64_t helper_fris(CPUSW64State *env, uint64_t a, uint64_t roundmode)
{
    uint64_t ir;
    float32 fr;

    if (roundmode == 5)
        roundmode = env->fpcr_round_mode;
    ir = sw64_float64_to_int64(env, a, roundmode, 1);
    fr = int64_to_float32(ir, &FP_STATUS);
    env->error_code |= soft_to_fpcr_error(env);
    return float32_to_s(fr);
}

uint64_t helper_frid(CPUSW64State *env, uint64_t a, uint64_t roundmode)
{
    float64 ret;
    if (roundmode == 5)
        roundmode = env->fpcr_round_mode;
    ret = int64_to_float64(sw64_float64_to_int64(env, a, roundmode, 1),
                                                         &FP_STATUS);
    env->error_code |= soft_to_fpcr_error(env);
    return ret;
}

uint64_t helper_fcvtdl(CPUSW64State *env, uint64_t a, uint64_t roundmode)
{
    return sw64_float64_to_int64(env, a, roundmode, 1);
}

uint64_t helper_fcvtdl_dyn(CPUSW64State *env, uint64_t a)
{
    uint64_t roundmode = (uint64_t)(env->fpcr_round_mode);
    return sw64_float64_to_int64(env, a, roundmode, 1);
}

uint64_t helper_cmovdl(CPUSW64State *env, uint64_t a, uint64_t roundmode)
{
    return sw64_float64_to_int64(env, a, roundmode, 1);
}

uint64_t helper_cmovdl_dyn(CPUSW64State *env, uint64_t a)
{
    uint64_t roundmode = (uint64_t)(env->fpcr_round_mode);
    return sw64_float64_to_int64(env, a, roundmode, 1);
}

uint64_t helper_cmovdlu(CPUSW64State *env, uint64_t a, uint64_t roundmode)
{
    return sw64_float64_to_int64(env, a, roundmode, 0);
}

uint64_t helper_cmovdlu_dyn(CPUSW64State *env, uint64_t a)
{
    uint64_t roundmode = (uint64_t)(env->fpcr_round_mode);
    return sw64_float64_to_int64(env, a, roundmode, 0);
}

uint64_t helper_cmovdw(CPUSW64State *env, uint64_t a, uint64_t roundmode)
{
    return sw64_float64_to_int32(env, a, roundmode, 1);
}

uint64_t helper_cmovdw_dyn(CPUSW64State *env, uint64_t a)
{
    uint64_t roundmode = (uint64_t)(env->fpcr_round_mode);
    return sw64_float64_to_int32(env, a, roundmode, 1);
}

uint64_t helper_cmovdwu(CPUSW64State *env, uint64_t a, uint64_t roundmode)
{
    return sw64_float64_to_int32(env, a, roundmode, 0);
}

uint64_t helper_cmovdwu_dyn(CPUSW64State *env, uint64_t a)
{
    uint64_t roundmode = (uint64_t)(env->fpcr_round_mode);
    return sw64_float64_to_int32(env, a, roundmode, 0);
}

uint64_t helper_fcvtsd(CPUSW64State *env, uint64_t a)
{
    float32 fa;
    float64 fr;

    fa = s_to_float32(a);
    fr = float32_to_float64(fa, &FP_STATUS);
    env->error_code = soft_to_fpcr_error(env);

    return fr;
}

uint64_t helper_fcvtds(CPUSW64State *env, uint64_t a)
{
    float32 fa;

    fa = float64_to_float32((float64)a, &FP_STATUS);
    env->error_code = soft_to_fpcr_error(env);

    return float32_to_s(fa);
}

uint64_t helper_fcvtwl(CPUSW64State *env, uint64_t a)
{
    int32_t ret;
    ret = (a >> 29) & 0x3fffffff;
    ret |= ((a >> 62) & 0x3) << 30;
    return (uint64_t)(int64_t)ret;
}

uint64_t helper_fcvtlw(CPUSW64State *env, uint64_t a)
{
    uint64_t ret;
    int64_t longhold = a;
    int32_t low, high;
    low = 0x80000000;
    high = 0x7fffffff;
    if (longhold < low) {
        env->error_code = FPCR_INE | FPCR_IOV;
        ret = INT64_MINNUM;
    } else if (longhold > high) {
        env->error_code = FPCR_INE | FPCR_IOV;
        ret = FINT32_MAXNUM;
    } else {
        ret = (a & 0x3fffffff) << 29;
        ret |= ((a >> 30) & 0x3) << 62;
    }
    return ret;
}

uint64_t helper_fadds(CPUSW64State *env, uint64_t a, uint64_t b)
{
    float32 fa, fb, fr;

    fa = s_to_float32(a);
    fb = s_to_float32(b);
    fr = float32_add(fa, fb, &FP_STATUS);

    env->error_code = soft_to_fpcr_error(env);
    return float32_to_s(fr);
}

/* Input handing without software completion.  Trap for all
   non-finite numbers.  */
uint64_t helper_faddd(CPUSW64State *env, uint64_t a, uint64_t b)
{
    float64 fa, fb, fr;

    fa = (float64)a;
    fb = (float64)b;
    fr = float64_add(fa, fb, &FP_STATUS);
    env->error_code = soft_to_fpcr_error(env);
    return (uint64_t)fr;
}

uint64_t helper_fsubs(CPUSW64State *env, uint64_t a, uint64_t b)
{
    float32 fa, fb, fr;

    fa = s_to_float32(a);
    fb = s_to_float32(b);
    fr = float32_sub(fa, fb, &FP_STATUS);
    env->error_code = soft_to_fpcr_error(env);
    return float32_to_s(fr);
}

uint64_t helper_fsubd(CPUSW64State *env, uint64_t a, uint64_t b)
{
    float64 fa, fb, fr;

    fa = (float64)a;
    fb = (float64)b;
    fr = float64_sub(fa, fb, &FP_STATUS);
    env->error_code = soft_to_fpcr_error(env);
    return (uint64_t)fr;
}

uint64_t helper_fmuls(CPUSW64State *env, uint64_t a, uint64_t b)
{
    float32 fa, fb, fr;

    fa = s_to_float32(a);
    fb = s_to_float32(b);
    fr = float32_mul(fa, fb, &FP_STATUS);
    env->error_code = soft_to_fpcr_error(env);
    return float32_to_s(fr);
}

uint64_t helper_fmuld(CPUSW64State *env, uint64_t a, uint64_t b)
{
    float64 fa, fb, fr;

    fa = (float64)a;
    fb = (float64)b;
    fr = float64_mul(fa, fb, &FP_STATUS);
    env->error_code = soft_to_fpcr_error(env);
    return (uint64_t)fr;
}

uint64_t helper_fdivs(CPUSW64State *env, uint64_t a, uint64_t b)
{
    float32 fa, fb, fr;

    fa = s_to_float32(a);
    fb = s_to_float32(b);
    fr = float32_div(fa, fb, &FP_STATUS);
    env->error_code = soft_to_fpcr_error(env);
    return float32_to_s(fr);
}

uint64_t helper_fdivd(CPUSW64State *env, uint64_t a, uint64_t b)
{
    float64 fa, fb, fr;

    fa = (float64)a;
    fb = (float64)b;
    fr = float64_div(fa, fb, &FP_STATUS);
    env->error_code = soft_to_fpcr_error(env);

    return (uint64_t)fr;
}

uint64_t helper_frecs(CPUSW64State *env, uint64_t a)
{
    float32 fa, fb, fr;

    fa = s_to_float32(a);
    fb = int64_to_float32(1, &FP_STATUS);
    fr = float32_div(fb, fa, &FP_STATUS);
    env->error_code = soft_to_fpcr_error(env);
    return float32_to_s(fr);
}

uint64_t helper_frecd(CPUSW64State *env, uint64_t a)
{
    float64 fa, fb, fr;

    fa = (float64)a;
    fb = int64_to_float64(1, &FP_STATUS);
    fr = float64_div(fb, fa, &FP_STATUS);
    env->error_code = soft_to_fpcr_error(env);

    return (uint64_t)fr;
}

uint64_t helper_fsqrts(CPUSW64State *env, uint64_t b)
{
    float32 fb, fr;
    fb = s_to_float32(b);
    fr = float32_sqrt(fb, &FP_STATUS);
    env->error_code = soft_to_fpcr_error(env);

    return float32_to_s(fr);
}

uint64_t helper_fsqrt(CPUSW64State *env, uint64_t b)
{
    float64 fr;

    fr = float64_sqrt(b, &FP_STATUS);
    env->error_code = soft_to_fpcr_error(env);

    return (uint64_t)fr;
}


uint64_t helper_fmas(CPUSW64State *env, uint64_t a, uint64_t b, uint64_t c)
{
    float32 fa, fb, fc, fr;
    fa = s_to_float32(a);
    fb = s_to_float32(b);
    fc = s_to_float32(c);

    fr = float32_muladd(fa, fb, fc, 0, &FP_STATUS);
    env->error_code = soft_to_fpcr_error(env);

    return float32_to_s(fr);
}

uint64_t helper_fmad(CPUSW64State *env, uint64_t a, uint64_t b, uint64_t c)
{
    float64 fr;

    fr = float64_muladd(a, b, c, 0, &FP_STATUS);
    env->error_code = soft_to_fpcr_error(env);

    return fr;
}


uint64_t helper_fmss(CPUSW64State *env, uint64_t a, uint64_t b, uint64_t c)
{
    float32 fa, fb, fc, fr;
    fa = s_to_float32(a);
    fb = s_to_float32(b);
    fc = s_to_float32(c);

    fr = float32_muladd(fa, fb, fc, float_muladd_negate_c, &FP_STATUS);
    env->error_code = soft_to_fpcr_error(env);

    return float32_to_s(fr);
}

uint64_t helper_fmsd(CPUSW64State *env, uint64_t a, uint64_t b, uint64_t c)
{
    float64 fr;

    fr = float64_muladd(a, b, c, float_muladd_negate_c, &FP_STATUS);
    env->error_code = soft_to_fpcr_error(env);

    return fr;
}


uint64_t helper_fnmas(CPUSW64State *env, uint64_t a, uint64_t b, uint64_t c)
{
    float32 fa, fb, fc, fr;
    fa = s_to_float32(a);
    fb = s_to_float32(b);
    fc = s_to_float32(c);
    int flag = float_muladd_negate_product;

    fr = float32_muladd(fa, fb, fc, flag, &FP_STATUS);
    env->error_code = soft_to_fpcr_error(env);

    return float32_to_s(fr);
}

uint64_t helper_fnmad(CPUSW64State *env, uint64_t a, uint64_t b, uint64_t c)
{
    float64 fr;
    int flag = float_muladd_negate_product;

    fr = float64_muladd(a, b, c, flag, &FP_STATUS);
    env->error_code = soft_to_fpcr_error(env);

    return fr;
}

uint64_t helper_fnmss(CPUSW64State *env, uint64_t a, uint64_t b, uint64_t c)
{
    float32 fa, fb, fc, fr;
    fa = s_to_float32(a);
    fb = s_to_float32(b);
    fc = s_to_float32(c);
    int flag = float_muladd_negate_product | float_muladd_negate_c;

    fr = float32_muladd(fa, fb, fc, flag, &FP_STATUS);
    env->error_code = soft_to_fpcr_error(env);

    return float32_to_s(fr);
}

uint64_t helper_fnmsd(CPUSW64State *env, uint64_t a, uint64_t b, uint64_t c)
{
    float64 fr;
    int flag = float_muladd_negate_product | float_muladd_negate_c;

    fr = float64_muladd(a, b, c, flag, &FP_STATUS);
    env->error_code = soft_to_fpcr_error(env);

    return fr;
}
uint64_t helper_load_fpcr(CPUSW64State *env)
{
    return cpu_sw64_load_fpcr(env);
}

void update_fpcr_status_mask(CPUSW64State *env)
{
    uint64_t t = 0;
    uint8_t exc_ctl = env->fpcr & FPCR_MASK(EXC_CTL);

    /* Don't mask the inv excp:
     * EXC_CTL1 = 1
     * EXC_CTL1 = 0, input denormal, DNZ=0
     * EXC_CTL1 = 0, no input denormal or DNZ=1, INVD = 0
     */
    if (env->fpcr & FPCR_MASK(DNZ)) {
        t |= EXC_M_DNO;
    }

    if (exc_ctl & 0x2) {
        t |= EXC_M_INE;
        if (exc_ctl & 0x1) {
            t |= (EXC_M_UNF | EXC_M_IOV);
        }
    } else {
        /* INV and DNO mask */
        if (env->fpcr & FPCR_MASK(INVD)) t |= EXC_M_INV;
        if (env->fpcr & FPCR_MASK(OVFD)) t |= EXC_M_OVF;
        if (env->fpcr & FPCR_MASK(UNFD)) {
            t |= EXC_M_UNF;
        }
        if (env->fpcr & FPCR_MASK(DZED)) t |= EXC_M_DZE;
        if (test_feature(env, SW64_FEATURE_CORE4)) {
            if (env->fpcr & FPCR_MASK(OVID)) {
                t |= EXC_M_IOV;
            }
            if (env->fpcr & FPCR_MASK(DNOD)) {
                t |= EXC_M_DNO;
            }
        }

        if (exc_ctl & 0x1) {
            t |= EXC_M_INE;
        } else {
            if (env->fpcr & FPCR_MASK(INED)) {
                t |= EXC_M_INE;
            }
        }
    }

    env->fpcr_exc_enable = t;
}

void helper_store_fpcr(CPUSW64State *env, uint64_t val)
{
    uint64_t fpcr = val;
    uint8_t ret;

    switch ((fpcr & FPCR_MASK(DYN)) >> FPCR_DYN_S) {
    case 0x0:
        ret = float_round_to_zero;
        break;
    case 0x1:
        ret = float_round_down;
        break;
    case 0x2:
        ret = float_round_nearest_even;
        break;
    case 0x3:
        ret = float_round_up;
        break;
    default:
        ret = float_round_nearest_even;
        break;
    }

    env->fpcr_round_mode = ret;

    env->fp_status.float_rounding_mode = ret;

    env->fpcr_flush_to_zero =
        (fpcr & FPCR_MASK(UNFD)) && (fpcr & FPCR_MASK(UNDZ));
    env->fp_status.flush_to_zero = env->fpcr_flush_to_zero;

    /* FIXME: Now the DNZ flag does not work int CORE3. */
    val &= ~0x3UL;
    val |= env->fpcr & 0x3UL;
    env->fpcr = val;
    update_fpcr_status_mask(env);
}

void helper_setfpcrx(CPUSW64State *env, uint64_t val)
{
        env->fpcr &= ~3UL;
        env->fpcr |= val & FPCR_MASK(EXC_CTL);
        update_fpcr_status_mask(env);
}

#ifndef CONFIG_USER_ONLY
static uint64_t fpcr_error_to_soft_exc(uint64_t exc)
{
    uint64_t ret = 0;

    if (unlikely(exc)) {
        ret |= CONVERT_BIT(exc, FPCR_INV, EXC_M_INV);
        ret |= CONVERT_BIT(exc, FPCR_DZE, EXC_M_DZE);
        ret |= CONVERT_BIT(exc, FPCR_OVF, EXC_M_OVF);
        ret |= CONVERT_BIT(exc, FPCR_UNF, EXC_M_UNF);
        ret |= CONVERT_BIT(exc, FPCR_INE, EXC_M_INE);
        ret |= CONVERT_BIT(exc, FPCR_IOV, EXC_M_IOV);
        ret |= CONVERT_BIT(exc, FPCR_DNO, EXC_M_DNO);
    }

    return ret;
}

static void fp_exc_raise1(CPUSW64State *env, uintptr_t retaddr,
                          uint64_t fpcr_error, uint32_t regno)
{
    uint64_t soft_exc = 0;

    if (unlikely(fpcr_error)) {
        env->fpcr |= fpcr_error;
        if (test_feature(env, SW64_FEATURE_CORE4)) {
            env->csr[WR_FREGS] = 0x1;
        }
        soft_exc = fpcr_error_to_soft_exc(fpcr_error);
    }

    if (soft_exc) {
        soft_exc &= ~(env->fpcr_exc_enable);
        if (soft_exc) {
            /* if FPCR[1] == 0, need to add EXC_M_SWC */
            if (!(env->fpcr & 0x2)) {
                soft_exc |= EXC_M_SWC;
            }
            /* add 5 bits destinatioin register field to EXC_SUM[REG] */
            soft_exc |= ((regno & 0x1f) << 8);
            arith_excp(env, retaddr, soft_exc, 1ull << regno);
        }
    }
}

void helper_fp_exc_raise(CPUSW64State *env, uint32_t regno)
{
    uint64_t fpcr_error = env->error_code;

    if (fpcr_error) {
        fp_exc_raise1(env, GETPC(), fpcr_error, regno);
    }
}
#endif

void helper_ieee_input(CPUSW64State *env, uint64_t val)
{
#ifndef CONFIG_USER_ONLY
    uint32_t exp = (uint32_t)(val >> 52) & 0x7ff;
    uint64_t frac = val & 0xfffffffffffffull;
    uint64_t fpcr_error = 0;

    if (exp == 0) {
        /* Denormals without /S raise an exception.  */
        if (frac != 0) {
            fpcr_error = FPCR_DNO | FPCR_INE;
        }
    } else if (exp == 0x7ff) {
        /* Infinity or NaN.  */
        fpcr_error = FPCR_INV;
    }
    fp_exc_raise1(env, GETPC(), fpcr_error, 32);
#endif
}

void helper_ieee_input_s(CPUSW64State *env, uint64_t val)
{
    if (unlikely(2 * val - 1 < 0x1fffffffffffffull) &&
        !env->fp_status.flush_inputs_to_zero) {
    }
}

static inline float64 t_to_float64(uint64_t a)
{
    /* Memory format is the same as float64 */
    CPU_DoubleU r;
    r.ll = a;
    return r.d;
}

uint64_t helper_fcmpun(CPUSW64State *env, uint64_t a, uint64_t b)
{
    float64 fa, fb;
    uint64_t ret = 0;

    fa = t_to_float64(a);
    fb = t_to_float64(b);

    if (float64_unordered_quiet(fa, fb, &FP_STATUS)) {
        ret = 0x4000000000000000ULL;
    }
    env->error_code = soft_to_fpcr_error(env);

    return ret;
}

uint64_t helper_fcmpeq(CPUSW64State *env, uint64_t a, uint64_t b)
{
    float64 fa, fb;
    uint64_t ret = 0;

    fa = t_to_float64(a);
    fb = t_to_float64(b);

    if (float64_eq_quiet(fa, fb, &FP_STATUS)) {
        ret = 0x4000000000000000ULL;
    }
    env->error_code = soft_to_fpcr_error(env);

    return ret;
}

uint64_t helper_fcmple(CPUSW64State *env, uint64_t a, uint64_t b)
{
    float64 fa, fb;
    uint64_t ret = 0;

    fa = t_to_float64(a);
    fb = t_to_float64(b);

    if (float64_le_quiet(fa, fb, &FP_STATUS)) {
        ret = 0x4000000000000000ULL;
    }
    env->error_code = soft_to_fpcr_error(env);

    return ret;
}

uint64_t helper_fcmplt(CPUSW64State *env, uint64_t a, uint64_t b)
{
    float64 fa, fb;
    uint64_t ret = 0;

    fa = t_to_float64(a);
    fb = t_to_float64(b);

    if (float64_lt_quiet(fa, fb, &FP_STATUS)) {
        ret = 0x4000000000000000ULL;
    }
    env->error_code = soft_to_fpcr_error(env);

    return ret;
}

uint64_t helper_fcmpge(CPUSW64State *env, uint64_t a, uint64_t b)
{
    float64 fa, fb;
    uint64_t ret = 0;

    fa = t_to_float64(a);
    fb = t_to_float64(b);

    if (float64_le_quiet(fb, fa, &FP_STATUS)) {
        ret = 0x4000000000000000ULL;
    }
    env->error_code = soft_to_fpcr_error(env);

    return ret;
}

uint64_t helper_fcmpgt(CPUSW64State *env, uint64_t a, uint64_t b)
{
    float64 fa, fb;
    uint64_t ret = 0;

    fa = t_to_float64(a);
    fb = t_to_float64(b);

    if (float64_lt_quiet(fb, fa, &FP_STATUS)) {
        ret = 0x4000000000000000ULL;
    }
    env->error_code = soft_to_fpcr_error(env);

    return ret;
}

uint64_t helper_fcmpge_s(CPUSW64State *env, uint64_t a, uint64_t b)
{
    float64 fa, fb;
    uint64_t ret = 0;

    /* Make sure va and vb is s float. */
    fa = float32_to_float64(s_to_float32(a), &FP_STATUS);
    fb = float32_to_float64(s_to_float32(b), &FP_STATUS);

    if (float64_le_quiet(fb, fa, &FP_STATUS)) {
        ret = 0x4000000000000000ULL;
    }
    env->error_code = soft_to_fpcr_error(env);

    return ret;
}

uint64_t helper_fcmple_s(CPUSW64State *env, uint64_t a, uint64_t b)
{
    float64 fa, fb;
    uint64_t ret = 0;

    /* Make sure va and vb is s float. */
    fa = float32_to_float64(s_to_float32(a), &FP_STATUS);
    fb = float32_to_float64(s_to_float32(b), &FP_STATUS);

    if (float64_le_quiet(fa, fb, &FP_STATUS)) {
        ret = 0x4000000000000000ULL;
    }
    env->error_code = soft_to_fpcr_error(env);

    return ret;
}

uint64_t helper_fcvtsh(CPUSW64State *env, uint64_t va, uint64_t vb, uint64_t vc)
{
    uint64_t temp = 0;
    int i = vc & 0x3;
    int bf = env->fpcr & FPCR_MASK(BF16);

    if (bf) {
        temp = float32_to_bfloat16(s_to_float32(va), &FP_STATUS);
    } else {
        temp = float32_to_float16(s_to_float32(va), 1, &FP_STATUS);
    }
    vb &= (~(0xffffull << (i * 16)));
    vb |= (temp << (i * 16));
    env->error_code = soft_to_fpcr_error(env);

    return vb;
}

uint64_t helper_fcvths(CPUSW64State *env, uint64_t a)
{
    float32 fr;
    int bf = env->fpcr & FPCR_MASK(BF16);

    if (bf) {
        fr = bfloat16_to_float32(a & 0xffffUL, &FP_STATUS);
    } else {
        fr = float16_to_float32(a & 0xffffUL, 1, &FP_STATUS);
    }
    env->error_code = soft_to_fpcr_error(env);

    return float32_to_s(fr);
}

void helper_vfcvtsh(CPUSW64State *env, uint64_t ra, uint64_t rb, uint64_t vc,
                    uint64_t rd)
{
    uint64_t temp = 0;
    int i;
    int bf = env->fpcr & FPCR_MASK(BF16);

    for (i = 0; i < 4; i++) {
        if (bf) {
            temp |= (uint64_t)float32_to_bfloat16(
                 s_to_float32(env->fr[ra + i * 32]), &FP_STATUS) << (i * 16);
        } else {
            temp |= (uint64_t)float32_to_float16(
                 s_to_float32(env->fr[ra + i * 32]), 1, &FP_STATUS)
                << (i * 16);
        }
    }
    for (i = 0; i < 4; i++) {
        if (i == (vc & 0x3)) {
            env->fr[rd + i * 32] = temp;
        } else {
            env->fr[rd + i * 32] = env->fr[rb + i * 32];
        }
    }
    env->error_code = soft_to_fpcr_error(env);
}

void helper_vfcvths(CPUSW64State *env, uint64_t ra, uint64_t vc, uint64_t rd)
{
    uint64_t temp;
    int i;
    int bf = env->fpcr & FPCR_MASK(BF16);

    temp = env->fr[ra + 32 * (vc & 0x3)];
    for (i = 0; i < 4; i++) {
        if (bf) {
            env->fr[rd + i * 32] = float32_to_s(bfloat16_to_float32(
                               (temp >> (i * 16)) & 0xffffUL, &FP_STATUS));
        } else {
            env->fr[rd + i * 32] = float32_to_s(float16_to_float32(
                               (temp >> (i * 16)) & 0xffffUL, 1, &FP_STATUS));
        }
    }
    env->error_code = soft_to_fpcr_error(env);
}
