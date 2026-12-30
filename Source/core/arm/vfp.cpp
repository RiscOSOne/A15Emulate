// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
// CoreV5TE - VFP (Vector Floating Point) coprocessor executor. See vfp.h.
//
// Executes cp10 (single-precision) / cp11 (double-precision) VFP instructions
// using the host's native IEEE-754 float/double arithmetic. Scalar operation
// only (VFP "vector mode" - LEN/STRIDE in FPSCR - is deprecated and unused by
// RISC OS / GCCSDK code). Re-homed from the author's own implementation.
#include <cmath>
#include <cstring>

#include "vfp.h"
#include "arm.h"

namespace corev5te {

thread_local VFP vfp;

// Bridge to the current CPU: the executor was written against a global `arm`
// register file + free-function memory access; route both to the live ARM
// instance (single CPU, emulator thread). Set once per vfp_opcode() entry.
static thread_local ARM* A;
static inline uint32_t mem_read32(uint32_t a)              { return A->ld32(a); }
static inline void     mem_write32(uint32_t a, uint32_t v) { A->st32(a, v); }

// FPSCR bit fields
#define FPSCR_N (1u << 31)
#define FPSCR_Z (1u << 30)
#define FPSCR_C (1u << 29)
#define FPSCR_V (1u << 28)

void
vfp_reset(void)
{
	memset(&vfp.regs, 0, sizeof(vfp.regs));
	vfp.fpscr = 0;
	vfp.fpexc = 0x40000000;              /* EN set */
	/* Cortex-A15 r4p0: VFPv3-D32, common subarchitecture v3. */
	vfp.fpsid = 0x410430F0;
	/* Cortex-A15 VFP/NEON feature registers (QEMU uses the same values). */
	vfp.mvfr0 = 0x10110222;
	vfp.mvfr1 = 0x11111111;
	vfp.mvfr2 = 0;
	vfp.present = 1;
}

/* --- register access (memcpy to stay clear of strict-aliasing) --- */

static double get_d(int n)      { double v; memcpy(&v, &vfp.regs.d[n & 31], 8); return v; }
static void   set_d(int n, double v) { memcpy(&vfp.regs.d[n & 31], &v, 8); }
static float  get_s(int n)      { float v;  memcpy(&v, &vfp.regs.s[n & 63], 4); return v; }
static void   set_s(int n, float v)  { memcpy(&vfp.regs.s[n & 63], &v, 4); }
static uint32_t get_sr(int n)   { return vfp.regs.s[n & 63]; }               /* raw bits */
static void   set_sr(int n, uint32_t v) { vfp.regs.s[n & 63] = v; }
static uint64_t get_dr(int n)   { return vfp.regs.d[n & 31]; }
static void   set_dr(int n, uint64_t v) { vfp.regs.d[n & 31] = v; }

/* register-number decode. Single-precision numbers put the extra bit in the
   LOW position; double-precision in the HIGH position. */
static int reg_d_double(uint32_t op) { return (((op >> 22) & 1) << 4) | ((op >> 12) & 0xf); }
static int reg_n_double(uint32_t op) { return (((op >> 7)  & 1) << 4) | ((op >> 16) & 0xf); }
static int reg_m_double(uint32_t op) { return (((op >> 5)  & 1) << 4) | ((op >> 0)  & 0xf); }
static int reg_d_single(uint32_t op) { return (((op >> 12) & 0xf) << 1) | ((op >> 22) & 1); }
static int reg_n_single(uint32_t op) { return (((op >> 16) & 0xf) << 1) | ((op >> 7)  & 1); }
static int reg_m_single(uint32_t op) { return (((op >> 0)  & 0xf) << 1) | ((op >> 5)  & 1); }

/* --- VFP modified immediate expansion (VMOV imm) --- */

static float
vfp_expand_imm_s(uint32_t imm8)   /* E=8, F=23 */
{
	uint32_t b7 = (imm8 >> 7) & 1;
	uint32_t b6 = (imm8 >> 6) & 1;
	uint32_t exp = (((b6 ^ 1) & 1) << 7) | ((b6 ? 0x1fu : 0u) << 2) | ((imm8 >> 4) & 3);
	uint32_t frac = (imm8 & 0xf) << 19;
	uint32_t bits = (b7 << 31) | (exp << 23) | frac;
	float v; memcpy(&v, &bits, 4); return v;
}

static double
vfp_expand_imm_d(uint32_t imm8)   /* E=11, F=52 */
{
	uint64_t b7 = (imm8 >> 7) & 1;
	uint64_t b6 = (imm8 >> 6) & 1;
	uint64_t exp = ((uint64_t)((b6 ^ 1) & 1) << 10) | ((uint64_t)(b6 ? 0xffu : 0u) << 2) | ((imm8 >> 4) & 3);
	uint64_t frac = (uint64_t)(imm8 & 0xf) << 48;
	uint64_t bits = (b7 << 63) | (exp << 52) | frac;
	double v; memcpy(&v, &bits, 8); return v;
}

/* --- compare -> FPSCR flags (like the ARM ARM FPCompare) --- */

static void
vfp_set_cmp_flags(double a, double b)
{
	uint32_t f;
	if (std::isnan(a) || std::isnan(b)) {
		f = FPSCR_C | FPSCR_V;                 /* unordered: 0011 */
	} else if (a == b) {
		f = FPSCR_Z | FPSCR_C;                 /* equal: 0110 */
	} else if (a < b) {
		f = FPSCR_N;                           /* less than: 1000 */
	} else {
		f = FPSCR_C;                           /* greater than: 0010 */
	}
	vfp.fpscr = (vfp.fpscr & 0x0fffffff) | f;
}

/* ==================================================================== */
/*  data-processing (CDP): bits 27-24 = 1110, bit4 = 0                   */
/* ==================================================================== */

static int
vfp_cdp(uint32_t op)
{
	const int dp = (op >> 8) & 1;          /* 0 = single (cp10), 1 = double (cp11) */
	/* opc1 is bits {23,21,20}; bit22 is the D register-extension bit and must
	   NOT be treated as part of the opcode (mask 0xb drops it). */
	const uint32_t opc1 = (op >> 20) & 0xb;
	const uint32_t opc3 = (op >> 6) & 3;
	const int op6 = (op >> 6) & 1;

	if (opc1 != 0xb) {
		/* three-register operations */
		int Dd = 0, Dn = 0, Dm = 0, Sd = 0, Sn = 0, Sm = 0;
		double a, b;

		if (dp) { Dd = reg_d_double(op); Dn = reg_n_double(op); Dm = reg_m_double(op); a = get_d(Dn); b = get_d(Dm); }
		else    { Sd = reg_d_single(op); Sn = reg_n_single(op); Sm = reg_m_single(op); a = get_s(Sn); b = get_s(Sm); }

		double r;
		switch (opc1) {
		case 0x0: /* VMLA / VMLS: Vd = Vd (+/-) Vn*Vm */
			r = op6 ? -(a * b) : (a * b);
			r = (dp ? get_d(Dd) : (double) get_s(Sd)) + r;
			break;
		case 0x1: /* VNMLS / VNMLA: Vd = -Vd (+/-) Vn*Vm */
			r = op6 ? -(a * b) : (a * b);
			r = -(dp ? get_d(Dd) : (double) get_s(Sd)) + r;
			break;
		case 0x2: /* VMUL / VNMUL */
			r = a * b;
			if (op6) r = -r;
			break;
		case 0x3: /* VADD / VSUB */
			r = op6 ? (a - b) : (a + b);
			break;
		case 0x8: /* VDIV */
			r = a / b;
			break;
		case 0x9: /* VFNMA (op6=1) / VFNMS (op6=0): fused, accumulator negated */
		case 0xa: /* VFMA  (op6=0) / VFMS  (op6=1): fused */
			if (dp) {
				double n = op6 ? -a : a;                    /* a = Vn, b = Vm */
				double acc = (opc1 == 0x9) ? -get_d(Dd) : get_d(Dd);
				set_d(Dd, fma(n, b, acc));
			} else {
				float n = op6 ? -(float) a : (float) a;
				float acc = (opc1 == 0x9) ? -get_s(Sd) : get_s(Sd);
				set_s(Sd, fmaf(n, (float) b, acc));
			}
			return 1;
		default:
			return 0;   /* genuinely unimplemented */
		}
		if (dp) set_d(Dd, r); else set_s(Sd, (float) r);
		return 1;
	}

	/* opc1 == 1011: "other" / single-operand forms */
	if (op6 == 0) {
		/* VMOV (immediate) - bits 7-6 == 00 */
		uint32_t imm8 = ((op >> 16) & 0xf) << 4 | (op & 0xf);
		if (dp) { int Dd = reg_d_double(op); set_d(Dd, vfp_expand_imm_d(imm8)); }
		else    { int Sd = reg_d_single(op); set_s(Sd, vfp_expand_imm_s(imm8)); }
		return 1;
	}

	const uint32_t opc2 = (op >> 16) & 0xf;
	int Dd = reg_d_double(op), Dm = reg_m_double(op);
	int Sd = reg_d_single(op), Sm = reg_m_single(op);

	switch (opc2) {
	case 0x0:
		if (opc3 == 1) {           /* VMOV (register) */
			if (dp) set_d(Dd, get_d(Dm)); else set_s(Sd, get_s(Sm));
		} else if (opc3 == 3) {    /* VABS */
			if (dp) set_d(Dd, fabs(get_d(Dm))); else set_s(Sd, fabsf(get_s(Sm)));
		} else return 0;
		return 1;
	case 0x1:
		if (opc3 == 1) {           /* VNEG */
			if (dp) set_d(Dd, -get_d(Dm)); else set_s(Sd, -get_s(Sm));
		} else if (opc3 == 3) {    /* VSQRT */
			if (dp) set_d(Dd, sqrt(get_d(Dm))); else set_s(Sd, sqrtf(get_s(Sm)));
		} else return 0;
		return 1;
	case 0x4:                          /* VCMP  (compare with reg) */
	case 0x5:                          /* VCMP  (compare with zero) */
		if (opc3 & 1) {
			double a = dp ? get_d(Dd) : (double) get_s(Sd);
			double b = (opc2 == 0x5) ? 0.0 : (dp ? get_d(Dm) : (double) get_s(Sm));
			vfp_set_cmp_flags(a, b);
			return 1;
		}
		return 0;
	case 0x7:                          /* VCVT between single and double */
		if (opc3 == 3) {
			if (dp) { set_s(reg_d_single(op), (float) get_d(Dm)); }   /* D->S */
			else    { set_d(reg_d_double(op), (double) get_s(Sm)); }  /* S->D */
			return 1;
		}
		return 0;
	case 0x8:                          /* VCVT float <- integer */
		if (opc3 & 1) {
			int is_signed = (op >> 7) & 1;           /* op<7> : 1=signed */
			int32_t iv = (int32_t) get_sr(reg_m_single(op));
			double r = is_signed ? (double) iv : (double) (uint32_t) iv;
			if (dp) set_d(Dd, r); else set_s(Sd, (float) r);
			return 1;
		}
		return 0;
	case 0xa: case 0xb: {             /* VCVT float <- fixed point, in place */
		const int width = (op & 0x80) ? 32 : 16;
		const int fraction = width - int(((op & 15) << 1) | ((op >> 5) & 1));
		if (fraction <= 0) return 0;
		const uint32_t raw = dp ? uint32_t(get_dr(Dd)) : get_sr(Sd);
		int64_t value = width == 32 ? raw : raw & 0xffff;
		if (opc2 == 0xa && (value & (1ll << (width - 1))))
			value -= 1ll << width;
		const double result = std::ldexp(double(value), -fraction);
		if (dp) set_d(Dd, result); else set_s(Sd, float(result));
		return 1;
	}
	case 0xe: case 0xf: {             /* VCVT fixed point <- float, toward zero */
		const int width = (op & 0x80) ? 32 : 16;
		const int fraction = width - int(((op & 15) << 1) | ((op >> 5) & 1));
		if (fraction <= 0) return 0;
		const bool sign = opc2 == 0xe;
		const int64_t limit = 1ll << (width - int(sign));
		const int64_t minimum = sign ? -limit : 0;
		const double scaled = std::ldexp(dp ? get_d(Dd) : double(get_s(Sd)), fraction);
		const double integral = std::trunc(scaled);
		int64_t result;
		if (std::isnan(scaled) || integral < minimum || integral >= limit) {
			result = std::isnan(scaled) ? 0 : integral < minimum ? minimum : limit-1;
			vfp.fpscr |= 1u;                 // invalid conversion
		} else {
			result = int64_t(integral);
			if (integral != scaled) vfp.fpscr |= 1u << 4; // inexact
		}
		if (dp) set_dr(Dd, uint64_t(result)); else set_sr(Sd, uint32_t(result));
		return 1;
	}
	case 0xc:                          /* VCVT unsigned int <- float */
	case 0xd:                          /* VCVT signed int <- float */
		if (opc3 & 1) {
			int is_signed = (opc2 == 0xd);
			double v = dp ? get_d(Dm) : (double) get_s(Sm);
			uint32_t bits;
			if (is_signed) { int32_t r = (int32_t) v; memcpy(&bits, &r, 4); }
			else           { uint32_t r = (uint32_t) v; bits = r; }
			set_sr(reg_d_single(op), bits);
			return 1;
		}
		return 0;
	default:
		return 0;
	}
}

/* ==================================================================== */
/*  MCR / MRC (single-word transfer): bits 27-24 = 1110, bit4 = 1        */
/* ==================================================================== */

// CP11 uses the transfer fields for NEON lanes. In particular, VDUP.8
// to a Q register has the same selector as CP10 system register writes.
static int
neon_core_transfer(uint32_t op, unsigned sel, bool load, unsigned rt)
{
    if (rt == 15 || (op & 15)) return 0;
    const unsigned dn = reg_n_double(op);
    const unsigned index = ((sel & 1) << 2) | ((op >> 5) & 3);
    const unsigned width = (sel & 2) ? 8 : (index & 1) ? 16 : 32;
    const uint64_t mask = (1ull << width) - 1;
    if (!load && (sel & 4)) {
        const bool quad = sel & 1;
        if ((quad && (dn & 1)) || (index & 2) || (width == 8 && (index & 1)))
            return 0;
        uint64_t bits = A->reg(rt) & mask;
        for (unsigned shift = width; shift < 64; shift *= 2)
            bits |= bits << shift;
        vfp.regs.d[dn] = bits;
        if (quad) vfp.regs.d[dn + 1] = bits;
        return 1;
    }

    if (width == 32 && ((index & 2) || (sel & 4))) return 0;
    const unsigned shift = (index * 8) & ~(width - 1);
    uint64_t &bits = vfp.regs.d[dn];
    if (load) {
        uint32_t value = (bits >> shift) & mask;
        if (!(sel & 4) && (value & (1u << (width - 1))))
            value |= ~uint32_t(mask);
        A->set_reg(rt, value);
    } else {
        bits = (bits & ~(mask << shift)) | ((A->reg(rt) & mask) << shift);
    }
    return 1;
}

static int
vfp_mcr_mrc(uint32_t op)
{
	const uint32_t sel = (op >> 21) & 7;
	const int L = (op >> 20) & 1;
	const int Rt = (op >> 12) & 0xf;

	if (op & 0x100) return neon_core_transfer(op, sel, L, Rt);
	if (sel == 0) {
		/* VMOV between an ARM reg and a single-precision reg */
		int Sn = reg_n_single(op);
		if (L) A->set_reg(Rt, get_sr(Sn));
		else   set_sr(Sn, A->reg(Rt));
		return 1;
	}
	if (sel == 7) {
		/* VMSR / VMRS system register (FPSID/FPSCR/FPEXC) */
		const uint32_t reg = (op >> 16) & 0xf;
		if (L) {
			uint32_t v;
			switch (reg) {
			case 0x0: v = vfp.fpsid; break;
			case 0x1: v = vfp.fpscr; break;
			case 0x5: v = vfp.mvfr2; break;
			case 0x6: v = vfp.mvfr1; break;
			case 0x7: v = vfp.mvfr0; break;
			case 0x8: v = vfp.fpexc; break;
			default:  v = 0; break;
			}
			if (Rt == 15) {
				/* VMRS APSR_nzcv, FPSCR - copy the FP flags to CPSR */
				A->set_cpsr_raw((A->cpsr() & 0x0fffffff) | (vfp.fpscr & 0xf0000000));
			} else {
				A->set_reg(Rt, v);
			}
		} else {
			uint32_t v = A->reg(Rt);
			switch (reg) {
			case 0x1: vfp.fpscr = v; break;
			case 0x8:
				/* Cortex-A15 does not implement asynchronous VFP
				 * exception signalling: EX and DEX are RES0. */
				vfp.fpexc = v & (1u << 30);
				break;
			default: break;   /* FPSID is read-only */
			}
		}
		return 1;
	}
	return 0;
}

/* ==================================================================== */
/*  MCRR / MRRC (two-word transfer): bits 27-21 = 1100 010              */
/* ==================================================================== */

static int
vfp_mcrr(uint32_t op)
{
	const int dp = (op >> 8) & 1;          /* cp11 -> one D reg, cp10 -> two S regs */
	const int L = (op >> 20) & 1;
	const int Rt  = (op >> 12) & 0xf;
	const int Rt2 = (op >> 16) & 0xf;

	if (dp) {
		int Dm = reg_m_double(op);
		if (L) {
			uint64_t v = get_dr(Dm);
			A->set_reg(Rt,  (uint32_t) v);
			A->set_reg(Rt2, (uint32_t) (v >> 32));
		} else {
			set_dr(Dm, ((uint64_t) A->reg(Rt2) << 32) | A->reg(Rt));
		}
	} else {
		int Sm = reg_m_single(op);
		if (L) { A->set_reg(Rt, get_sr(Sm)); A->set_reg(Rt2, get_sr(Sm + 1)); }
		else   { set_sr(Sm, A->reg(Rt)); set_sr(Sm + 1, A->reg(Rt2)); }
	}
	return 1;
}

/* ==================================================================== */
/*  load / store (LDC / STC): VLDR/VSTR/VLDM/VSTM                        */
/* ==================================================================== */

static int
vfp_ldst(uint32_t op)
{
	const int dp = (op >> 8) & 1;          /* cp11 -> D regs, cp10 -> S regs */
	const int P = (op >> 24) & 1;
	const int U = (op >> 23) & 1;
	const int W = (op >> 21) & 1;
	const int L = (op >> 20) & 1;
	const int Rn = (op >> 16) & 0xf;
	const uint32_t imm8 = op & 0xff;

	uint32_t base = A->reg(Rn);

	if (P && !W) {
		/* VLDR / VSTR : single register, immediate offset */
		uint32_t addr = U ? (base + (imm8 << 2)) : (base - (imm8 << 2));
		int slot = dp ? 2 * reg_d_double(op) : reg_d_single(op);
		if (A->vector_ram(addr, &vfp.regs.s[slot], dp ? 8 : 4, L)) return 1;
		if (!A->vector_access(addr, dp ? 8 : 4, L)) return 1;
		if (dp) {
			int Dd = reg_d_double(op);
			if (L) {
				uint32_t lo = mem_read32(addr), hi = mem_read32(addr + 4);
				set_dr(Dd, ((uint64_t) hi << 32) | lo);
			} else {
				uint64_t v = get_dr(Dd);
				mem_write32(addr, (uint32_t) v);
				mem_write32(addr + 4, (uint32_t) (v >> 32));
			}
		} else {
			int Sd = reg_d_single(op);
			if (L) set_sr(Sd, mem_read32(addr));
			else   mem_write32(addr, get_sr(Sd));
		}
		return 1;
	}

	/* VLDM / VSTM / VPUSH / VPOP : register list */
	int count = dp ? (imm8 >> 1) : imm8;   /* number of registers */
	int first = dp ? reg_d_double(op) : reg_d_single(op);
	uint32_t addr = U ? base : (base - (imm8 << 2));

	if (first + count <= (dp ? 32 : 64) &&
	    A->vector_ram(addr, &vfp.regs.s[dp ? first * 2 : first], count * (dp ? 8 : 4), L)) {
		if (W) A->set_reg(Rn, U ? (base + (imm8 << 2)) : (base - (imm8 << 2)));
		return 1;
	}
	if (!A->vector_access(addr, count * (dp ? 8 : 4), L)) return 1;
	for (int i = 0; i < count; i++) {
		if (dp) {
			int r = (first + i) & 31;
			if (L) {
				uint32_t lo = mem_read32(addr), hi = mem_read32(addr + 4);
				set_dr(r, ((uint64_t) hi << 32) | lo);
			} else {
				uint64_t v = get_dr(r);
				mem_write32(addr, (uint32_t) v);
				mem_write32(addr + 4, (uint32_t) (v >> 32));
			}
			addr += 8;
		} else {
			int r = (first + i) & 63;
			if (L) set_sr(r, mem_read32(addr));
			else   mem_write32(addr, get_sr(r));
			addr += 4;
		}
	}

	if (W) {
		A->set_reg(Rn, U ? (base + (imm8 << 2)) : (base - (imm8 << 2)));
	}
	return 1;
}

/* ==================================================================== */
/*  top-level dispatch                                                   */
/* ==================================================================== */

int
vfp_opcode(ARM& c, uint32_t op)
{
	A = &c;

	const uint32_t cp = (op >> 8) & 0xf;
	if (cp != 10 && cp != 11) {
		return 0;                          /* not a VFP coprocessor */
	}

	// With FPEXC.EN clear the OS uses the undefined instruction trap
	// to switch contexts. System identification and FPEXC stay accessible.
	if (c.arch_v7() && !(vfp.fpexc & (1u << 30))) {
		const unsigned reg = (op >> 16) & 15;
		const bool system = (op & 0x0fe00fff) == 0x0ee00a10;
		if (!system || reg == 1) return 0;
	}

	const uint32_t top = (op >> 24) & 0xf;

	if (top == 0xc || top == 0xd) {
		return ((op & 0x0fe00000) == 0x0c400000) ? vfp_mcrr(op) : vfp_ldst(op);
	} else if (top == 0xe) {
		return (op & 0x10) ? vfp_mcr_mrc(op) : vfp_cdp(op);
	}
	return 0;
}

} // namespace corev5te
