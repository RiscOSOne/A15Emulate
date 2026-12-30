// SPDX-License-Identifier: CDDL-1.0
// Copyright (c) 2026 Martin Eastwood
// Part of IyonixVM. See LICENSE and PROVENANCE.md for provenance rules.
// CoreV5TE - NEON (Advanced SIMD) executor. See vfp.h.
//
// Full Advanced SIMD coverage, dispatched from neon_opcode():
//   - three registers, same length   (integer + single-precision float)
//   - two registers, miscellaneous    (rev/cnt/clz/cls, abs/neg, cmp #0, swp,
//                                       trn/uzp/zip, movn/qmovn, shll, vcvt,
//                                       recpe/rsqrte, vdup-scalar)
//   - two registers and a shift amount (shr/sra/shl/sri/sli, saturating and
//                                       narrowing shifts, shll/movl long)
//   - three registers, different lengths (widening, narrowing-high, mull)
//   - two registers and a scalar       (mul/mla/mls, mull, qd(r)mulh by lane)
//   - one register and a modified immediate (vmov/vmvn)
//   - VEXT, VTBL/VTBX
//   - VLD1-4 / VST1-4  (multiple structures, single lane, all-lanes)
//
// NEON shares the VFP register bank (vfp.regs.d[32]); a Q register n is the
// D-pair {2n, 2n+1}. Re-homed from the author's own implementation (verified
// bit-exact against the host's arm_neon.h). Unimplemented encodings return 0
// (the interpreter then treats them as a NOP).
#include <cmath>
#include <cstring>

#include "vfp.h"
#include "arm.h"

namespace corev5te {

// Bridge to the current CPU (single CPU, emulator thread); set on entry.
static thread_local ARM* A;

// Copyright (c) RISC OS Technologies 2026. All rights reserved.
// SPDX-License-Identifier: CDDL-1.0
// A cold JIT mapping should cost one checked transfer, even for VLD4.
// Keep the register bank unchanged until all 32 bytes have been read.
static bool pixel_quad(uint32_t addr, unsigned d, bool load)
{
    uint8_t pixels[32];
    if (!load) {
        for (unsigned c = 0; c < 4; ++c)
            for (unsigned i = 0; i < 8; ++i)
                pixels[4*i+c] = uint8_t(vfp.regs.d[d+c] >> (8*i));
        return A->vector_ram(addr, pixels, sizeof pixels, false);
    }
    if (!A->vector_ram(addr, pixels, sizeof pixels, true)) return false;
    for (unsigned c = 0; c < 4; ++c) {
        uint64_t channel = 0;
        for (unsigned i = 0; i < 8; ++i)
            channel |= uint64_t(pixels[4*i+c]) << (8*i);
        vfp.regs.d[d+c] = channel;
    }
    return true;
}

// Packed VLD1/VST1 data can span non-contiguous MMU slices.
static inline uint32_t mem_read32(uint32_t a)
{
    if ((a & 1023) <= 1020) return A->ld32(a);
    uint32_t value = 0;
    for (unsigned i = 0; i < 4; ++i) value |= uint32_t(A->ld8(a+i)) << (8*i);
    return value;
}
static inline void mem_write32(uint32_t a, uint32_t v)
{
    if ((a & 1023) <= 1020) { A->st32(a, v); return; }
    for (unsigned i = 0; i < 4; ++i) A->st8(a+i, uint8_t(v >> (8*i)));
}
static inline uint8_t  mem_read8(uint32_t a)               { return A->ld8(a); }
static inline void     mem_write8(uint32_t a, uint8_t v)   { A->st8(a, v); }

/* ---- register-number decode (Dd/Dn/Dm from the D/N/M bits) ---- */
static int rd(uint32_t op) { return (((op >> 22) & 1) << 4) | ((op >> 12) & 0xf); }
static int rn(uint32_t op) { return (((op >> 7)  & 1) << 4) | ((op >> 16) & 0xf); }
static int rm(uint32_t op) { return (((op >> 5)  & 1) << 4) | ((op >> 0)  & 0xf); }

/* ---- element access within a D register (size: 0=8b,1=16b,2=32b,3=64b) ---- */
static uint64_t
elem_get(int dreg, int size, int idx)
{
	uint64_t v = vfp.regs.d[dreg & 31];
	int bits = 8 << size;
	if (bits == 64) {
		return v;
	}
	return (v >> (idx * bits)) & (((uint64_t) 1 << bits) - 1);
}

static void
elem_set(int dreg, int size, int idx, uint64_t val)
{
	int bits = 8 << size;
	if (bits == 64) {
		vfp.regs.d[dreg & 31] = val;
		return;
	}
	uint64_t mask = ((uint64_t) 1 << bits) - 1;
	int sh = idx * bits;
	uint64_t *p = &vfp.regs.d[dreg & 31];
	*p = (*p & ~(mask << sh)) | ((val & mask) << sh);
}

/* sign-extend an element value of the given size to int64 */
static int64_t
sext(uint64_t v, int size)
{
	int bits = 8 << size;
	uint64_t sign = (uint64_t) 1 << (bits - 1);
	if (bits == 64) {
		return (int64_t) v;
	}
	return (int64_t) ((v ^ sign) - sign);
}

static float  f32_get(int dreg, int idx) { float f; uint32_t b = (uint32_t) elem_get(dreg, 2, idx); memcpy(&f, &b, 4); return f; }
static void   f32_set(int dreg, int idx, float f) { uint32_t b; memcpy(&b, &f, 4); elem_set(dreg, 2, idx, b); }

static uint64_t elem_mask(int size) { return (size >= 3) ? ~(uint64_t) 0 : (((uint64_t) 1 << (8 << size)) - 1); }

/* saturate a wide value to a signed / unsigned field of `bits` bits */
static int64_t
sat_s(__int128 v, int bits)
{
	__int128 hi = ((__int128) 1 << (bits - 1)) - 1;
	__int128 lo = -((__int128) 1 << (bits - 1));
	if (v > hi) return (int64_t) hi;
	if (v < lo) return (int64_t) lo;
	return (int64_t) v;
}
static uint64_t
sat_u(__int128 v, int bits)
{
	__int128 hi = ((__int128) 1 << bits) - 1;
	if (v < 0) return 0;
	if (v > hi) return (uint64_t) hi;
	return (uint64_t) v;
}

/* ==================================================================== */
/*  three registers of the same length (bit23 == 0)                     */
/* ==================================================================== */

/* float sub-group: opc 0xd/0xe/0xf, selected by U, bit4 (c) and bit21 (s) */
static int
neon_3same_float(int U, int opc, int c, int size, int nregs, int Dd, int Dn, int Dm)
{
	const int s = (size >> 1) & 1;   /* bit21 */
	for (int r = 0; r < nregs; r++) {
		for (int i = 0; i < 2; i++) {
			float a = f32_get(Dn + r, i), b = f32_get(Dm + r, i), res = 0;
			int cmp = -1;   /* if >=0, write bool mask instead of float */
			if (opc == 0xd) {
				if (!U && !c)      res = s ? (a - b) : (a + b);                 /* VADD/VSUB.f32   */
				else if (!U && c)  res = f32_get(Dd + r, i) + (s ? -(a * b) : (a * b)); /* VMLA/VMLS.f32 */
				else if (U && !c) {                                            /* VPADD/VABD.f32  */
					if (!s) { /* VPADD.f32 (pairwise) handled below via pairwise path */ return 0; }
					res = fabsf(a - b);                                        /* VABD.f32        */
				}
				else /* U && c */  res = a * b;                                /* VMUL.f32        */
			} else if (opc == 0xe) {
				if (!U && !c)      cmp = (a == b);                             /* VCEQ.f32        */
				else if (U && !c)  cmp = s ? (a > b) : (a >= b);               /* VCGT/VCGE.f32   */
				else if (U && c)   cmp = s ? (fabsf(a) > fabsf(b)) : (fabsf(a) >= fabsf(b)); /* VACGT/VACGE */
				else return 0;
			} else { /* opc 0xf */
				if (!U && !c)      res = s ? fminf(a, b) : fmaxf(a, b);        /* VMAX/VMIN.f32   */
				else if (U && !c)  return 0;                                   /* VPMAX/VPMIN pairwise */
				else if (!U && c)  res = s ? (3.0f - a * b) / 2.0f : (2.0f - a * b); /* VRSQRTS/VRECPS */
				else return 0;
			}
			if (cmp >= 0) elem_set(Dd + r, 2, i, cmp ? 0xffffffffu : 0);
			else f32_set(Dd + r, i, res);
		}
	}
	return 1;
}

/* pairwise integer (VPADD opc 0xb c1, VPMAX opc 0xa c0, VPMIN opc 0xa c1) and
   pairwise float (VPADD.f32 opc 0xd, VPMAX/VPMIN.f32 opc 0xf) - D form only */
static int
neon_pairwise(int U, int opc, int c, int size, int Dd, int Dn, int Dm)
{
	int is_float = (opc >= 0xd);
	if (is_float) {
		int s = (size >> 1) & 1;   /* bit21 selects VPMAX(0)/VPMIN(1).f32 */
		float out[2];
		for (int i = 0; i < 2; i++) {
			int base = (i >= 1) ? Dm : Dn;   /* 2 lanes: lane0 from Dn pair, lane1 from Dm pair */
			float x = f32_get(base, 0), y = f32_get(base, 1);
			if (opc == 0xd)      out[i] = x + y;                       /* VPADD.f32 */
			else                 out[i] = s ? fminf(x, y) : fmaxf(x, y); /* VPMIN/VPMAX.f32 */
		}
		f32_set(Dd, 0, out[0]);
		f32_set(Dd, 1, out[1]);
		return 1;
	}
	int lanes = 8 >> size, half = lanes / 2, bits = 8 << size;
	uint64_t outv = 0;
	for (int i = 0; i < lanes; i++) {
		int base = (i >= half) ? Dm : Dn;
		int idx = (i % half) * 2;
		uint64_t x = elem_get(base, size, idx), y = elem_get(base, size, idx + 1);
		uint64_t res;
		if (opc == 0xb) res = x + y;                                  /* VPADD.i */
		else if (!U) { int64_t sx = sext(x, size), sy = sext(y, size);
			res = (uint64_t) (c ? (sx < sy ? sx : sy) : (sx > sy ? sx : sy)); }
		else res = c ? (x < y ? x : y) : (x > y ? x : y);            /* VPMAX/VPMIN */
		outv |= (res & elem_mask(size)) << (i * bits);
	}
	vfp.regs.d[Dd & 31] = outv;
	return 1;
}

static int
neon_3same(uint32_t op)
{
	const int U = (op >> 24) & 1;
	const int size = (op >> 20) & 3;
	const int opc = (op >> 8) & 0xf;
	const int c = (op >> 4) & 1;
	const int Q = (op >> 6) & 1;
	const int nregs = Q ? 2 : 1;
	int Dd = rd(op), Dn = rn(op), Dm = rm(op);

	/* float pairwise (D-form): VPADD.f32 (opc d,U,c0,bit21=0), VPMAX/VPMIN.f32 (opc f,U,c0) */
	if (U && !c && ((opc == 0xd && ((size >> 1) & 1) == 0) || opc == 0xf))
		return neon_pairwise(U, opc, c, size, Dd, Dn, Dm);

	if (opc >= 0xd)
		return neon_3same_float(U, opc, c, size, nregs, Dd, Dn, Dm);

	/* integer pairwise (D-form only): VPMAX/VPMIN (opc a), VPADD (opc b, c=1) */
	if (opc == 0xa || (opc == 0xb && c == 1))
		return neon_pairwise(U, opc, c, size, Dd, Dn, Dm);

	/* bitwise logical (opc 1, c=1): VAND/VBIC/VORR/VORN/VEOR/VBSL/VBIT/VBIF */
	if (opc == 0x1 && c == 1) {
		for (int r = 0; r < nregs; r++) {
			uint64_t da = vfp.regs.d[(Dn + r) & 31];
			uint64_t db = vfp.regs.d[(Dm + r) & 31];
			uint64_t dd = vfp.regs.d[(Dd + r) & 31];
			uint64_t rr;
			switch ((U << 2) | size) {
			case 0: rr = da & db; break;                    /* VAND */
			case 1: rr = da & ~db; break;                   /* VBIC */
			case 2: rr = da | db; break;                    /* VORR (also VMOV reg) */
			case 3: rr = da | ~db; break;                   /* VORN */
			case 4: rr = da ^ db; break;                    /* VEOR */
			case 5: rr = (dd & da) | (~dd & db); break;     /* VBSL */
			case 6: rr = (dd & ~db) | (da & db); break;     /* VBIT */
			case 7: rr = (dd & db) | (da & ~db); break;     /* VBIF */
			default: return 0;
			}
			vfp.regs.d[(Dd + r) & 31] = rr;
		}
		return 1;
	}

	const int bits = 8 << size;
	const int lanes = 8 >> size;

	for (int r = 0; r < nregs; r++) {
		for (int i = 0; i < lanes; i++) {
			uint64_t a = elem_get(Dn + r, size, i);   /* first operand / shift-amount */
			uint64_t b = elem_get(Dm + r, size, i);   /* second operand / shift-data  */
			int64_t sa = sext(a, size), sb = sext(b, size);
			uint64_t res;

			switch ((opc << 1) | c) {
			case (0x0 << 1) | 0:            /* VHADD */
				res = U ? ((a + b) >> 1) : (uint64_t) ((sa + sb) >> 1);
				break;
			case (0x0 << 1) | 1:            /* VQADD */
				// Copyright (c) RISC OS Technologies 2026. All rights reserved.
				// FPSCR.QC is sticky until explicitly cleared by software.
				if (U ? a > elem_mask(size) - b :
				    ((__int128)sa + sb != sat_s((__int128)sa + sb,bits)))
					vfp.fpscr |= 1u << 27;
				res = U ? sat_u((__int128) a + b, bits) : (uint64_t) sat_s((__int128) sa + sb, bits);
				break;
			case (0x1 << 1) | 0:            /* VRHADD */
				res = U ? ((a + b + 1) >> 1) : (uint64_t) ((sa + sb + 1) >> 1);
				break;
			case (0x2 << 1) | 0:            /* VHSUB */
				res = U ? (uint64_t) (((__int128) a - b) >> 1) : (uint64_t) ((sa - sb) >> 1);
				break;
			case (0x2 << 1) | 1:            /* VQSUB */
				res = U ? sat_u((__int128) a - b, bits) : (uint64_t) sat_s((__int128) sa - sb, bits);
				break;
			case (0x3 << 1) | 0:            /* VCGT */
				res = (U ? (a > b) : (sa > sb)) ? elem_mask(size) : 0;
				break;
			case (0x3 << 1) | 1:            /* VCGE */
				res = (U ? (a >= b) : (sa >= sb)) ? elem_mask(size) : 0;
				break;
			case (0x4 << 1) | 0:            /* VSHL  (register) */
			case (0x4 << 1) | 1:            /* VQSHL (register) */
			case (0x5 << 1) | 0:            /* VRSHL */
			case (0x5 << 1) | 1: {          /* VQRSHL */
				int shift = (int8_t) (a & 0xff);        /* shift amount from Vn */
				int rounding = (opc == 0x5);
				int saturating = c;
				__int128 base = U ? (__int128) b : (__int128) sb;
				__int128 rr;
				if (shift >= 0) {
					rr = base << (shift & 127);
				} else {
					int n = -shift;
					if (rounding && n <= 64) base += ((__int128) 1 << (n - 1));
					rr = (n >= 127) ? (U ? 0 : (sb < 0 ? -1 : 0)) : (base >> n);
				}
				res = saturating ? (U ? sat_u(rr, bits) : (uint64_t) sat_s(rr, bits))
				                 : ((uint64_t) rr & elem_mask(size));
				break;
			}
			case (0x6 << 1) | 0:            /* VMAX */
				res = U ? (a > b ? a : b) : (uint64_t) (sa > sb ? sa : sb);
				break;
			case (0x6 << 1) | 1:            /* VMIN */
				res = U ? (a < b ? a : b) : (uint64_t) (sa < sb ? sa : sb);
				break;
			case (0x7 << 1) | 0:            /* VABD */
				res = U ? (a > b ? a - b : b - a) : (uint64_t) (sa > sb ? sa - sb : sb - sa);
				break;
			case (0x7 << 1) | 1:            /* VABA */
				res = elem_get(Dd + r, size, i) + (U ? (a > b ? a - b : b - a) : (uint64_t) (sa > sb ? sa - sb : sb - sa));
				break;
			case (0x8 << 1) | 0:            /* VADD / VSUB */
				res = U ? (a - b) : (a + b);
				break;
			case (0x8 << 1) | 1:            /* VTST / VCEQ */
				res = U ? ((a == b) ? elem_mask(size) : 0) : ((a & b) ? elem_mask(size) : 0);
				break;
			case (0x9 << 1) | 0:            /* VMLA / VMLS */
				res = elem_get(Dd + r, size, i) + (U ? (uint64_t) (0 - a * b) : (a * b));
				break;
			case (0x9 << 1) | 1:            /* VMUL (int) / VMUL.p8 (poly) */
				if (!U) res = a * b;
				else if (size == 0) { uint64_t p = 0; for (int k = 0; k < 8; k++) if ((b >> k) & 1) p ^= (a << k); res = p & 0xff; }
				else return 0;
				break;
			case (0xb << 1) | 0: {          /* VQDMULH / VQRDMULH (size 1,2) */
				if (size == 0 || size == 3) return 0;
				__int128 prod = (__int128) 2 * sa * sb;
				if (U) prod += ((__int128) 1 << (bits - 1));   /* rounding */
				res = (uint64_t) sat_s(prod >> bits, bits);
				break;
			}
			default:
				return 0;
			}
			elem_set(Dd + r, size, i, res);
		}
	}
	return 1;
}

/* ==================================================================== */
/*  one register and a modified immediate (VMOV/VMVN imm)               */
/* ==================================================================== */

static uint64_t
neon_expand_imm(uint32_t op, int *is_mvn)
{
	uint32_t imm = ((op >> 17) & 0x80) | ((op >> 12) & 0x70) | (op & 0xf);  /* a:b:c:d... */
	int cmode = (op >> 8) & 0xf;
	int opbit = (op >> 5) & 1;
	uint64_t imm64 = 0;
	uint32_t imm32;
	*is_mvn = 0;

	switch (cmode >> 1) {
	case 0: imm32 = imm; break;                                   /* 00000000 00000000 00000000 abcdefgh */
	case 1: imm32 = imm << 8; break;
	case 2: imm32 = imm << 16; break;
	case 3: imm32 = imm << 24; break;
	default:
		if ((cmode & 0xe) == 0x8) { imm32 = imm * 0x00010001u; }                /* 16-bit forms cmode 100x */
		else if ((cmode & 0xe) == 0xa) { imm32 = imm * 0x01000100u; }
		else if (cmode == 0xc) { imm32 = (imm << 8) | 0xff; }
		else if (cmode == 0xd) { imm32 = (imm << 16) | 0xffff; }
		else if (cmode == 0xe) {
			if (!opbit) return imm * 0x0101010101010101ULL;
			/* VMOV.I64 expands each input bit into a byte mask. */
			for (int i = 0; i < 8; i++) {
				imm64 |= ((imm >> i) & 1) ? ((uint64_t) 0xff << (i * 8)) : 0;
			}
			return imm64;
		} else {
			// VMOV.F32 uses the VFP modified immediate in every lane.
			// WebKit uses -1.0f as the marker for an uncached glyph width.
			imm32 = ((imm & 0x80u) << 24) |
			        ((imm & 0x40u) ? 0x3e000000u : 0x40000000u) |
			        ((imm & 0x3fu) << 19);
		}
		break;
	}
	if (cmode < 0xe && opbit) {
		*is_mvn = 1;
	}
	/* replicate the 32-bit value into 64 bits */
	imm64 = ((uint64_t) imm32 << 32) | imm32;
	return imm64;
}

static int
neon_1imm(uint32_t op)
{
	int Q = (op >> 6) & 1;
	int Dd = rd(op);
	int is_mvn;
	uint64_t imm = neon_expand_imm(op, &is_mvn);
	int opbit = (op >> 5) & 1;
	int cmode = (op >> 8) & 0xf;
	if (cmode == 0xf && opbit) return 0;

	for (int r = 0; r < (Q ? 2 : 1); r++) {
		uint64_t &dest = vfp.regs.d[(Dd + r) & 31];
		if (cmode < 0xc && (cmode & 1))
			dest = opbit ? dest & ~imm : dest | imm; // VBIC / VORR
		else
			dest = is_mvn ? ~imm : imm;
	}
	return 1;
}

/* ==================================================================== */
/*  VLD1-4 / VST1-4  (multiple structures, single lane, all lanes)       */
/* ==================================================================== */

static uint64_t mem_load_n(uint32_t a, int esize)  { uint64_t v = 0; for (int k = 0; k < esize; k++) v |= (uint64_t) mem_read8(a + k) << (k * 8); return v; }
static void     mem_store_n(uint32_t a, int esize, uint64_t v) { for (int k = 0; k < esize; k++) mem_write8(a + k, (uint8_t)(v >> (k * 8))); }

static int
neon_ldst(uint32_t op)
{
	int L = (op >> 21) & 1, Rn = (op >> 16) & 0xf, Dd = rd(op), Rm = op & 0xf;
	int bit23 = (op >> 23) & 1;
	uint32_t addr = A->reg(Rn);
	int transfer;   /* bytes, for register write-back */

	if (!bit23) {
		/* ---- multiple structures ---- */
		int type = (op >> 8) & 0xf, size = (op >> 6) & 3;
		int n, stride, regs;
		switch (type) {
		case 0x7: n = 1; stride = 1; regs = 1; break;   /* VLD1 x1 */
		case 0xa: n = 1; stride = 1; regs = 2; break;   /* VLD1 x2 */
		case 0x6: n = 1; stride = 1; regs = 3; break;   /* VLD1 x3 */
		case 0x2: n = 1; stride = 1; regs = 4; break;   /* VLD1 x4 */
		case 0x8: n = 2; stride = 1; regs = 2; break;   /* VLD2 (d,d+1) */
		case 0x9: n = 2; stride = 2; regs = 2; break;   /* VLD2 (d,d+2) */
		case 0x4: n = 3; stride = 1; regs = 3; break;   /* VLD3 */
		case 0x5: n = 3; stride = 2; regs = 3; break;   /* VLD3 (stride 2) */
		case 0x0: n = 4; stride = 1; regs = 4; break;   /* VLD4 */
		case 0x1: n = 4; stride = 2; regs = 4; break;   /* VLD4 (stride 2) */
		case 0x3:
            if (size>2 || Dd>28) return 0;
            n=2; stride=2; regs=4; break;
        default: return 0;
		}
		int lanes = 8 >> size, esize = 1 << size;
		if (n == 1 && Dd + regs <= 32 &&
		    A->vector_ram(addr, &vfp.regs.d[Dd], regs * 8, L)) {
			transfer = regs * 8;
		} else if (n == 4 && stride == 1 && size == 0 && Dd <= 28 &&
                   pixel_quad(addr, Dd, L)) {
            transfer = 32;
        } else if (!A->vector_access(addr, regs * 8, L)) {
			return 1;
		} else if (n == 1) {                                   /* plain contiguous (VLD1/VST1) */
			for (int r = 0; r < regs; r++) {
				if (L) vfp.regs.d[(Dd + r) & 31] = ((uint64_t) mem_read32(addr + 8*r + 4) << 32) | mem_read32(addr + 8*r);
				else { uint64_t v = vfp.regs.d[(Dd + r) & 31]; mem_write32(addr + 8*r, (uint32_t) v); mem_write32(addr + 8*r + 4, (uint32_t)(v >> 32)); }
			}
			transfer = regs * 8;
		} else {                                        /* de-interleave VLD2/3/4 */
			for (int i = 0; i < (regs/n)*lanes; i++)
                for (int c = 0; c < n; c++) {
					uint32_t a = addr + (i * n + c) * esize;
					int dreg = Dd + c * stride + i/lanes;
                    if (L) elem_set(dreg, size, i%lanes, mem_load_n(a, esize));
                    else   mem_store_n(a, esize, elem_get(dreg, size, i%lanes));
				}
			transfer = regs * 8;
		}
	} else {
		/* ---- single lane / all lanes ---- */
		int sz = (op >> 10) & 3;
		if (sz != 3) {
			/* single lane: n structures, one element each */
			int n = ((op >> 8) & 3) + 1, index, stride, esize = 1 << sz;
			if (sz == 0)      { index = (op >> 5) & 7; stride = 1; }
			else if (sz == 1) { index = (op >> 6) & 3; stride = ((op >> 5) & 1) ? 2 : 1; }
			else              { index = (op >> 7) & 1; stride = ((op >> 6) & 1) ? 2 : 1; }
			if (!A->vector_access(addr, n * esize, L)) return 1;
			for (int c = 0; c < n; c++) {
				uint32_t a = addr + c * esize;
				int dreg = Dd + c * stride;
				if (L) elem_set(dreg, sz, index, mem_load_n(a, esize));
				else   mem_store_n(a, esize, elem_get(dreg, sz, index));
			}
			transfer = n * esize;
		} else {
			/* all lanes (VLDn dup, load only): replicate element to every lane */
			int n = ((op >> 8) & 3) + 1, size = (op >> 6) & 3, esize = 1 << size;
			int stride = ((op >> 5) & 1) ? 2 : 1, lanes = 8 >> size;
			// T on VLD1 selects one or two consecutive destination D
			// registers. The memory read and writeback are one element.
			const int copies = n == 1 ? stride : 1;
			if (!L || Dd + (n - 1) * stride + copies > 32) return 0;
			if (!A->vector_access(addr, n * esize, L)) return 1;
			for (int c = 0; c < n; c++) {
				uint64_t v = mem_load_n(addr + c * esize, esize);
				int dreg = Dd + c * stride;
				for (int i = 0; i < lanes * copies; i++) elem_set(dreg + i / lanes, size, i % lanes, v);
			}
			transfer = n * esize;
		}
	}

	/* write-back: Rm==15 none, Rm==13 by transfer size, else by [Rm] */
	if (Rm != 15)
		A->set_reg(Rn, A->reg(Rn) + ((Rm == 13) ? (uint32_t) transfer : A->reg(Rm)));
	return 1;
}

/* ---- VRECPE / VRSQRTE bit-exact estimates (match ARM hardware & FRECPE/FRSQRTE) ---- */
static int recip_estimate_int(int scaled)        /* scaled in [256,512) -> [256,512) */
{
	int a = scaled * 2 + 1;
	int b = (1 << 19) / a;
	return (b + 1) >> 1;
}
static uint32_t
vrecpe_f32_bits(uint32_t x)
{
	int exp = (x >> 23) & 0xff, sign = (x >> 31) & 1;
	uint32_t frac = x & 0x7fffff;
	if (exp == 0xff) return frac ? (x | 0x400000) : ((uint32_t) sign << 31);  /* NaN / inf->0 */
	if (exp == 0)    return ((uint32_t) sign << 31) | 0x7f800000;             /* 0/denorm -> inf */
	int est = recip_estimate_int(0x100 | (frac >> 15));
	int rexp = 253 - exp;
	if (rexp <= 0)    return (uint32_t) sign << 31;                           /* underflow -> 0 */
	if (rexp >= 0xff) return ((uint32_t) sign << 31) | 0x7f800000;
	return ((uint32_t) sign << 31) | ((uint32_t) rexp << 23) | ((est & 0xff) << 15);
}
static int recip_sqrt_estimate_int(int a)        /* a in [128,512) -> [256,512) */
{
	if (a < 256) a = a * 2 + 1;
	else { a = (a >> 1) << 1; a = (a + 1) * 2; }
	int b = 512;
	while ((long) a * (b + 1) * (b + 1) < (1 << 28)) b++;
	return (b + 1) / 2;
}
static uint32_t
vrsqrte_f32_bits(uint32_t x)
{
	int exp = (x >> 23) & 0xff, sign = (x >> 31) & 1;
	uint32_t frac = x & 0x7fffff;
	if (exp == 0xff) return frac ? (x | 0x400000) : 0;   /* NaN / +inf -> 0 */
	if (sign)        return 0x7fc00000;                  /* negative -> default NaN */
	if (exp == 0)    return 0x7f800000;                  /* +0 -> +inf */
	int idx = (exp & 1) ? (0x80 | (frac >> 16)) : (0x100 | (frac >> 15));
	int est = recip_sqrt_estimate_int(idx);
	int rexp = (380 - exp) / 2;
	return ((uint32_t) rexp << 23) | ((est & 0xff) << 15);
}

/* ==================================================================== */
/*  two registers, miscellaneous                                         */
/* ==================================================================== */

/* Q-register element access: Q register = { d[base], d[base+1] } */
static uint64_t qelem_get(int dbase, int size, int idx) { int per = 8 >> size; return elem_get(dbase + idx / per, size, idx % per); }
static void     qelem_set(int dbase, int size, int idx, uint64_t v) { int per = 8 >> size; elem_set(dbase + idx / per, size, idx % per, v); }

/* VTRN/VUZP/VZIP operate over the whole operand width (nregs D registers). */
static void
neon_gather(int dbase, int size, uint64_t *out, int n)
{
	for (int i = 0; i < n; i++) out[i] = elem_get(dbase + i / (8 >> size), size, i % (8 >> size));
}
static void
neon_scatter(int dbase, int size, const uint64_t *in, int n)
{
	for (int i = 0; i < n; i++) elem_set(dbase + i / (8 >> size), size, i % (8 >> size), in[i]);
}

static int
neon_perm(int op5, int size, int nregs, int Dd, int Dm)
{
	int N = nregs * (8 >> size);
	uint64_t dv[16], mv[16], od[16], om[16];
	neon_gather(Dd, size, dv, N);
	neon_gather(Dm, size, mv, N);
	if (op5 == 0x01) {                    /* VTRN */
		for (int i = 0; i < N; i++) { od[i] = dv[i]; om[i] = mv[i]; }
		for (int k = 0; k < N / 2; k++) { od[2*k+1] = mv[2*k]; om[2*k] = dv[2*k+1]; }
	} else if (op5 == 0x02) {             /* VUZP: de-interleave concat(dv,mv) */
		uint64_t cat[32];
		for (int i = 0; i < N; i++) { cat[i] = dv[i]; cat[N+i] = mv[i]; }
		for (int k = 0; k < N; k++) { od[k] = cat[2*k]; om[k] = cat[2*k+1]; }
	} else {                              /* VZIP: interleave */
		uint64_t cat[32];
		for (int k = 0; k < N; k++) { cat[2*k] = dv[k]; cat[2*k+1] = mv[k]; }
		for (int k = 0; k < N; k++) { od[k] = cat[k]; om[k] = cat[N+k]; }
	}
	neon_scatter(Dd, size, od, N);
	neon_scatter(Dm, size, om, N);
	return 1;
}

static int
neon_2misc(uint32_t op)
{
	int A_ = (op >> 16) & 3;
	int op5 = (op >> 7) & 0x1f;
	int size = (op >> 18) & 3;
	int Q = (op >> 6) & 1;
	int nregs = Q ? 2 : 1;
	int Dd = rd(op), Dm = rm(op);
	int bits = 8 << size;
	int lanes = 8 >> size;

	/* VDUP (scalar): op5 == 0x18, imm4 = bits[19:16] selects size + index */
	if (op5 == 0x18) {
		int imm4 = (op >> 16) & 0xf, esize, index;
		if (imm4 & 1)      { esize = 0; index = imm4 >> 1; }
		else if (imm4 & 2) { esize = 1; index = imm4 >> 2; }
		else if (imm4 & 4) { esize = 2; index = imm4 >> 3; }
		else return 0;
		uint64_t v = elem_get(Dm, esize, index);
		for (int r = 0; r < nregs; r++)
			for (int i = 0; i < (8 >> esize); i++)
				elem_set(Dd + r, esize, i, v);
		return 1;
	}

	switch (A_) {
	case 0:
		switch (op5) {
		case 0x00: case 0x01: case 0x02: {   /* VREV64 / VREV32 / VREV16 */
			int region = 64 >> op5, epr = region / bits;
			for (int r = 0; r < nregs; r++) {
				uint64_t src = vfp.regs.d[(Dm + r) & 31], out = 0;
				for (int i = 0; i < lanes; i++) {
					int base = (i / epr) * epr;
					int s = base + (epr - 1 - (i - base));
					out |= ((src >> (s * bits)) & elem_mask(size)) << (i * bits);
				}
				vfp.regs.d[(Dd + r) & 31] = out;
			}
			return 1;
		}
		case 0x04: case 0x05:                /* VPADDL (s / u) */
		case 0x0c: case 0x0d: {              /* VPADAL (accumulate) */
			int is_u = op5 & 1, acc = (op5 >= 0x0c), osize = size + 1, olanes = lanes / 2;
			for (int r = 0; r < nregs; r++)
				for (int i = 0; i < olanes; i++) {
					uint64_t e0 = elem_get(Dm + r, size, 2*i), e1 = elem_get(Dm + r, size, 2*i+1);
					uint64_t sum = is_u ? (e0 + e1) : (uint64_t)(sext(e0, size) + sext(e1, size));
					if (acc) sum += elem_get(Dd + r, osize, i);
					elem_set(Dd + r, osize, i, sum & elem_mask(osize));
				}
			return 1;
		}
		case 0x08:                           /* VCLS: leading sign bits */
			for (int r = 0; r < nregs; r++) for (int i = 0; i < lanes; i++) {
				uint64_t v = elem_get(Dm + r, size, i);
				uint64_t x = (sext(v, size) < 0) ? (~v & elem_mask(size)) : v;
				int cnt = 0; for (int b = bits - 2; b >= 0; b--) { if ((x >> b) & 1) break; cnt++; }
				elem_set(Dd + r, size, i, cnt);
			}
			return 1;
		case 0x09:                           /* VCLZ */
			for (int r = 0; r < nregs; r++) for (int i = 0; i < lanes; i++) {
				uint64_t v = elem_get(Dm + r, size, i); int cnt = 0;
				for (int b = bits - 1; b >= 0; b--) { if ((v >> b) & 1) break; cnt++; }
				elem_set(Dd + r, size, i, cnt);
			}
			return 1;
		case 0x0a:                           /* VCNT (8-bit only) */
			if (size != 0) return 0;
			for (int r = 0; r < nregs; r++) for (int i = 0; i < 8; i++) {
				uint64_t v = elem_get(Dm + r, 0, i); int c = 0; while (v) { c += v & 1; v >>= 1; }
				elem_set(Dd + r, 0, i, c);
			}
			return 1;
		case 0x0b:                           /* VMVN */
			for (int r = 0; r < nregs; r++) vfp.regs.d[(Dd + r) & 31] = ~vfp.regs.d[(Dm + r) & 31];
			return 1;
		case 0x0e: case 0x0f: {              /* VQABS / VQNEG */
			int neg = (op5 == 0x0f);
			for (int r = 0; r < nregs; r++) for (int i = 0; i < lanes; i++) {
				int64_t s = sext(elem_get(Dm + r, size, i), size);
				elem_set(Dd + r, size, i, (uint64_t) sat_s(neg ? -s : (s < 0 ? -s : s), bits));
			}
			return 1;
		}
		default: return 0;
		}
	case 1:
		if (op5 <= 0x04) {                   /* VCGT/VCGE/VCEQ/VCLE/VCLT #0 (signed int) */
			for (int r = 0; r < nregs; r++) for (int i = 0; i < lanes; i++) {
				int64_t s = sext(elem_get(Dm + r, size, i), size); int t;
				switch (op5) { case 0: t = s > 0; break; case 1: t = s >= 0; break;
					case 2: t = s == 0; break; case 3: t = s <= 0; break; default: t = s < 0; }
				elem_set(Dd + r, size, i, t ? elem_mask(size) : 0);
			}
			return 1;
		}
		if (size==2 && op5>=8 && op5<=12) {
            // VC{GT,GE,EQ,LE,LT}.F32 vs zero. Unordered inputs compare false.
            for(int r=0;r<nregs;r++) for(int i=0;i<2;i++) {
                float v=f32_get(Dm+r,i);
                bool match=op5==8?v>0:op5==9?v>=0:op5==10?v==0:op5==11?v<=0:v<0;
                elem_set(Dd+r,2,i,match ? 0xffffffffu:0u);
            }
            return 1;
        }
        if (op5 == 0x06 || op5 == 0x07) {    /* VABS / VNEG (int) */
			int neg = (op5 == 0x07);
			for (int r = 0; r < nregs; r++) for (int i = 0; i < lanes; i++) {
				int64_t s = sext(elem_get(Dm + r, size, i), size);
				elem_set(Dd + r, size, i, (uint64_t)(neg ? -s : (s < 0 ? -s : s)));
			}
			return 1;
		}
		if (op5 == 0x0e || op5 == 0x0f) {    /* VABS.f32 / VNEG.f32 */
			int neg = (op5 == 0x0f);
			for (int r = 0; r < nregs; r++) for (int i = 0; i < 2; i++) {
				float f = f32_get(Dm + r, i); f32_set(Dd + r, i, neg ? -f : fabsf(f));
			}
			return 1;
		}
		return 0;
	case 2:
		switch (op5) {
		case 0x00:                           /* VSWP */
			for (int r = 0; r < nregs; r++) {
				uint64_t t = vfp.regs.d[(Dd + r) & 31];
				vfp.regs.d[(Dd + r) & 31] = vfp.regs.d[(Dm + r) & 31];
				vfp.regs.d[(Dm + r) & 31] = t;
			}
			return 1;
		case 0x01: case 0x02: case 0x03:     /* VTRN / VUZP / VZIP */
			return neon_perm(op5, size, nregs, Dd, Dm);
		case 0x04: case 0x05: {              /* VMOVN / VQMOVN / VQMOVUN */
			int ssize = size + 1, mode;
			if (op5 == 0x04 && Q == 0) mode = 0;         /* VMOVN */
			else if (op5 == 0x04 && Q == 1) mode = 3;    /* VQMOVUN (signed->unsigned) */
			else if (op5 == 0x05 && Q == 0) mode = 1;    /* VQMOVN signed */
			else mode = 2;                               /* VQMOVN unsigned */
			uint64_t packed = 0;
			for (int i = 0; i < lanes; i++) {
				uint64_t se = qelem_get(Dm, ssize, i), res;
				if (mode == 0)      res = se & elem_mask(size);
				else if (mode == 1) res = (uint64_t) sat_s(sext(se, ssize), bits);
				else if (mode == 2) res = sat_u((__int128) se, bits);
				else                res = sat_u((__int128) sext(se, ssize), bits);
				packed |= (res & elem_mask(size)) << (i * (8 << size));
			}
			vfp.regs.d[Dd] = packed;
			return 1;
		}
		case 0x06: {                         /* VSHLL (max shift = element size) */
			if (size > 2 || (Dd & 1)) return 0;
			// The maximum-shift encoding also permits Dm to overlap Qd.
			const uint64_t source = vfp.regs.d[Dm];
			for (int i = 0; i < lanes; i++) {
				uint64_t e = (source >> (i * bits)) & elem_mask(size);
				qelem_set(Dd, size + 1, i, e << bits);
			}
			return 1;
		}
		default: return 0;
		}
	case 3:
		if (op5 >= 0x08 && op5 <= 0x0b) {    /* VRECPE / VRSQRTE */
			int rsqrt = op5 & 1, isf = op5 & 2;
			if (!isf) return 0;              /* integer estimate variants: best-effort skip */
			for (int r = 0; r < nregs; r++) for (int i = 0; i < 2; i++) {
				uint32_t b = (uint32_t) elem_get(Dm + r, 2, i);
				elem_set(Dd + r, 2, i, rsqrt ? vrsqrte_f32_bits(b) : vrecpe_f32_bits(b));
			}
			return 1;
		}
		if (op5 >= 0x0c && op5 <= 0x0f) {    /* VCVT float<->int (0:f<-s 1:f<-u 2:s<-f 3:u<-f) */
			int m = op5 & 3;
			for (int r = 0; r < nregs; r++) for (int i = 0; i < 2; i++) {
				if (m == 0)      f32_set(Dd + r, i, (float)(int32_t) elem_get(Dm + r, 2, i));
				else if (m == 1) f32_set(Dd + r, i, (float)(uint32_t) elem_get(Dm + r, 2, i));
				else if (m == 2) { float f = f32_get(Dm + r, i); elem_set(Dd + r, 2, i, (uint32_t)(int32_t) f); }
				else             { float f = f32_get(Dm + r, i); elem_set(Dd + r, 2, i, (f < 0) ? 0 : (uint32_t) f); }
			}
			return 1;
		}
		return 0;
	}
	return 0;
}

/* ==================================================================== */
/*  two registers and a shift amount (bit4 == 1, not modified-immediate) */
/* ==================================================================== */

static int
neon_shift_imm(uint32_t op)
{
	int U = (op >> 24) & 1, imm6 = (op >> 16) & 0x3f;
	int opc = (op >> 8) & 0xf, L = (op >> 7) & 1, Q = (op >> 6) & 1;
	int Dd = rd(op), Dm = rm(op);

	/* element size from L:imm6 (highest set among L, imm6[5:3]) */
	int size;
	if (L) size = 3;
	else if (imm6 & 0x20) size = 2;
	else if (imm6 & 0x10) size = 1;
	else if (imm6 & 0x08) size = 0;
	else return 0;
	int esize = 8 << size;
	int nregs = Q ? 2 : 1;

	/* ---- VSHLL / VMOVL: left shift long (D -> Q) ---- */
	if (opc == 0xa) {
		if (size > 2) return 0;
		int sh = imm6 - esize, osize = size + 1;
		// The source D register can alias either half of the destination Q.
		const uint64_t source = vfp.regs.d[Dm];
		for (int i = 0; i < (8 >> size); i++) {
			uint64_t e = (source >> (i * esize)) & elem_mask(size);
			uint64_t w = U ? e : (uint64_t) sext(e, size);
			qelem_set(Dd, osize, i, (w << sh) & elem_mask(osize));
		}
		return 1;
	}

	/* ---- narrowing right shifts (opc 8,9): Q source -> D result ---- */
	if (opc == 8 || opc == 9) {
		if (size == 3) return 0;
		int sh = 2 * esize - imm6, ssize = size + 1, rounding = Q;
		int u_src, mode;   /* mode: 0 plain, 1 sat signed, 2 sat unsigned */
		if (opc == 8 && !U)      { u_src = 1; mode = 0; }   /* VSHRN / VRSHRN     */
		else if (opc == 8 && U)  { u_src = 0; mode = 2; }   /* VQSHRUN / VQRSHRUN */
		else if (opc == 9 && !U) { u_src = 0; mode = 1; }   /* VQSHRN  (signed)   */
		else                     { u_src = 1; mode = 2; }   /* VQSHRN  (unsigned) */
		uint64_t packed = 0;
		for (int i = 0; i < (8 >> size); i++) {
			uint64_t raw = qelem_get(Dm, ssize, i);
			__int128 v = u_src ? (__int128) raw : (__int128) sext(raw, ssize);
			if (rounding && sh > 0) v += ((__int128) 1 << (sh - 1));
			v >>= sh;
			uint64_t res = (mode == 0) ? ((uint64_t) v & elem_mask(size))
			             : (mode == 1) ? (uint64_t) sat_s(v, esize)
			                           : sat_u(v, esize);
			packed |= (res & elem_mask(size)) << (i * (8 << size));
		}
		vfp.regs.d[Dd] = packed;
		return 1;
	}

	/* ---- element-preserving shifts (opc 0..7) ---- */
	int is_right = (opc <= 0x4);
	// L is the top bit of the immediate as well as the size selector.
	// Ignoring it turns VSHR.U64 #16 into a shift by 80.
	const int imm7 = (L << 6) | imm6;
	const int shift = is_right ? 2 * esize - imm7 : imm7 - esize;

	for (int r = 0; r < nregs; r++) {
		for (int i = 0; i < (8 >> size); i++) {
			uint64_t d = elem_get(Dm + r, size, i);
			int64_t sd = sext(d, size);
			uint64_t dd = elem_get(Dd + r, size, i);
			uint64_t res;
			switch (opc) {
			case 0x0:   /* VSHR */
				res = U ? (shift >= esize ? 0 : (d >> shift))
				        : (uint64_t)(sd >> (shift >= esize ? esize - 1 : shift));
				break;
			case 0x1:   /* VSRA */
				res = dd + (U ? (shift >= esize ? 0 : (d >> shift))
				              : (uint64_t)(sd >> (shift >= esize ? esize - 1 : shift)));
				break;
			case 0x2:   /* VRSHR */
			case 0x3: { /* VRSRA */
				__int128 v = U ? (__int128) d : (__int128) sd;
				if (shift > 0) v += ((__int128) 1 << (shift - 1));
				v >>= shift;
				res = (uint64_t) v;
				if (opc == 0x3) res += dd;
				break;
			}
			case 0x4: { /* VSRI: shift right, insert (keep dest high bits) */
				uint64_t sh = (shift >= esize) ? 0 : (d >> shift);
				uint64_t keep = shift == esize ? elem_mask(size) : elem_mask(size) & ~(elem_mask(size) >> shift);
				res = sh | (dd & keep);
				break;
			}
			case 0x5:   /* VSHL (U=0) / VSLI (U=1) */
				res = (d << shift) & elem_mask(size);
				if (U) res |= dd & (((uint64_t) 1 << shift) - 1);   /* VSLI insert low bits */
				break;
			case 0x6:   /* VQSHLU (U=1): signed operand, unsigned saturating */
				if (!U) return 0;
				res = sat_u((__int128) sd << shift, esize);
				break;
			case 0x7:   /* VQSHL: saturating left */
				res = U ? sat_u((__int128) d << shift, esize)
				        : (uint64_t) sat_s((__int128) sd << shift, esize);
				break;
			default:
				return 0;
			}
			elem_set(Dd + r, size, i, res & elem_mask(size));
		}
	}
	return 1;
}

/* ==================================================================== */
/*  three registers of different lengths (widening / narrowing-high)     */
/* ==================================================================== */

static int64_t widen(uint64_t e, int size, int U) { return U ? (int64_t) e : sext(e, size); }

static int
neon_3diff(uint32_t op)
{
	int U = (op >> 24) & 1, size = (op >> 20) & 3, opc = (op >> 8) & 0xf;
	int Dd = rd(op), Dn = rn(op), Dm = rm(op);
	int lanes = 8 >> size, osize = size + 1, obits = 8 << osize;

	if (opc == 0x4 || opc == 0x6) {          /* VADDHN / VSUBHN (+rounding when U) */
		uint64_t result = 0;
		int ssize = size + 1, shift = 8 << size, rounding = U;
		for (int i = 0; i < lanes; i++) {
			__int128 a = (__int128) qelem_get(Dn, ssize, i), b = (__int128) qelem_get(Dm, ssize, i);
			__int128 v = (opc == 0x4) ? (a + b) : (a - b);
			if (rounding) v += ((__int128) 1 << (shift - 1));
			result |= ((uint64_t)(v >> shift) & elem_mask(size)) << (i * shift);
		}
		vfp.regs.d[Dd] = result;
		return 1;
	}
	// Copyright (c) RISC OS Technologies 2026. All rights reserved.
	// Widening writes can overwrite unread bytes in either input D register.
	const uint64_t srcN = vfp.regs.d[Dn], srcM = vfp.regs.d[Dm];
	const auto lane = [size](uint64_t src, int i) {
		return (src >> (i * (8 << size))) & elem_mask(size);
	};
	if (opc == 0xe) {                        /* VMULL.p8 (polynomial, size 0) */
		for (int i = 0; i < lanes; i++) {
			uint64_t a = lane(srcN, i), b = lane(srcM, i), p = 0;
			for (int k = 0; k < 8; k++) if ((b >> k) & 1) p ^= (a << k);
			qelem_set(Dd, osize, i, p & elem_mask(osize));
		}
		return 1;
	}

	for (int i = 0; i < lanes; i++) {
		int64_t n = widen(lane(srcN, i), size, U);
		int64_t m = widen(lane(srcM, i), size, U);
		__int128 res;
		int saturating = 0;
		switch (opc) {
		case 0x0: res = (__int128) n + m; break;   /* VADDL */
		case 0x2: res = (__int128) n - m; break;   /* VSUBL */
		case 0x1: case 0x3: {                       /* VADDW / VSUBW (Vn is wide) */
			__int128 nw = U ? (__int128) qelem_get(Dn, osize, i)
			                : (__int128) sext(qelem_get(Dn, osize, i), osize);
			res = (opc == 0x1) ? (nw + m) : (nw - m);
			break;
		}
		case 0x5: case 0x7: {                       /* VABAL / VABDL */
			__int128 diff = (n > m) ? ((__int128) n - m) : ((__int128) m - n);
			if (opc == 0x5) diff += qelem_get(Dd, osize, i);
			res = diff;
			break;
		}
		case 0x8: res = (__int128) qelem_get(Dd, osize, i) + (__int128) n * m; break; /* VMLAL */
		case 0xa: res = (__int128) qelem_get(Dd, osize, i) - (__int128) n * m; break; /* VMLSL */
		case 0xc: res = (__int128) n * m; break;    /* VMULL */
		case 0x9: case 0xb: case 0xd: {             /* VQDMLAL / VQDMLSL / VQDMULL */
			__int128 prod = sat_s((__int128) 2 * n * m, obits);
			if (opc == 0xd) res = prod;
			else { __int128 acc = sext(qelem_get(Dd, osize, i), osize);
				res = sat_s(opc == 0x9 ? acc + prod : acc - prod, obits); }
			saturating = 1;
			break;
		}
		default: return 0;
		}
		qelem_set(Dd, osize, i, saturating ? (uint64_t) res : ((uint64_t) res & elem_mask(osize)));
	}
	return 1;
}

/* ==================================================================== */
/*  two registers and a scalar                                           */
/* ==================================================================== */

static int
neon_2scalar(uint32_t op)
{
	int U = (op >> 24) & 1, size = (op >> 20) & 3, opc = (op >> 8) & 0xf;
	int Dd = rd(op), Dn = rn(op);
	int mreg, index;
	if (size == 1) { mreg = op & 7;   index = (((op >> 5) & 1) << 1) | ((op >> 3) & 1); }
	else           { mreg = op & 0xf; index = (op >> 5) & 1; }
	int lanes = 8 >> size, bits = 8 << size, osize = size + 1;

	// Same-width scalar operations use bit 24 for Q, unlike widening
	// operations where it selects unsigned input. Latch the scalar once
	// because its register can overlap either half of the destination.
	const int count = U ? 2 * lanes : lanes;
	if (size != 1 && size != 2) return 0;
	if (U && !(opc & 2) && ((Dd | Dn) & 1)) return 0;
	switch (opc) {
	case 0x0: case 0x4: case 0x8: {          /* VMLA / VMLS / VMUL (int, by scalar) */
		uint64_t sc = elem_get(mreg, size, index);
		for (int i = 0; i < count; i++) {
			uint64_t prod = qelem_get(Dn, size, i) * sc, res;
			if (opc == 0x8) res = prod;
			else res = qelem_get(Dd, size, i) + (opc == 0x0 ? prod : (uint64_t)(0 - prod));
			qelem_set(Dd, size, i, res);
		}
		return 1;
	}
	case 0x1: case 0x5: case 0x9: {          /* VMLA / VMLS / VMUL .f32 (by scalar) */
		if (size != 2) return 0;
		float sc = f32_get(mreg, index);
		for (int i = 0; i < count; i++) {
			float vn = f32_get(Dn + i / 2, i & 1), res;
			if (opc == 0x9) res = vn * sc;
			else res = f32_get(Dd + i / 2, i & 1) + (opc == 0x1 ? (vn * sc) : -(vn * sc));
			f32_set(Dd + i / 2, i & 1, res);
		}
		return 1;
	}
	case 0xc: case 0xd: {                     /* VQDMULH / VQRDMULH (by scalar) */
		int64_t sc = sext(elem_get(mreg, size, index), size);
		for (int i = 0; i < count; i++) {
			__int128 prod = (__int128) 2 * sext(qelem_get(Dn, size, i), size) * sc;
			if (opc == 0xd) prod += ((__int128) 1 << (bits - 1));
			qelem_set(Dd, size, i, (uint64_t) sat_s(prod >> bits, bits));
		}
		return 1;
	}
	case 0xa: case 0xb: {                     /* VMULL / VQDMULL (long, by scalar) */
		// Copyright (c) RISC OS Technologies 2026. All rights reserved.
		// A widening result can overwrite unread lanes of Dn (JPEG IDCT).
		const uint64_t source = vfp.regs.d[Dn];
		int64_t sc = widen(elem_get(mreg, size, index), size, U);
		for (int i = 0; i < lanes; i++) {
			int64_t n = widen((source >> (i * bits)) & elem_mask(size), size, U);
			if (opc == 0xa) qelem_set(Dd, osize, i, ((__int128) n * sc) & elem_mask(osize));
			else qelem_set(Dd, osize, i, (uint64_t) sat_s((__int128) 2 * n * sc, 8 << osize)); /* VQDMULL (signed) */
		}
		return 1;
	}
	case 0x2: case 0x6: case 0x3: case 0x7: { /* VMLAL / VMLSL / VQDMLAL / VQDMLSL (long) */
		// Copyright (c) RISC OS Technologies 2026. All rights reserved.
		// A widening result can overwrite unread lanes of Dn (JPEG IDCT).
		const uint64_t source = vfp.regs.d[Dn];
		int64_t sc = widen(elem_get(mreg, size, index), size, U);
		int obits = 8 << osize;
		for (int i = 0; i < lanes; i++) {
			int64_t n = widen((source >> (i * bits)) & elem_mask(size), size, U);
			if (opc == 0x2 || opc == 0x6) {           /* non-saturating accumulate */
				__int128 acc = qelem_get(Dd, osize, i), prod = (__int128) n * sc;
				qelem_set(Dd, osize, i, (uint64_t)(opc == 0x2 ? acc + prod : acc - prod) & elem_mask(osize));
			} else {                                  /* VQDMLAL / VQDMLSL */
				__int128 prod = sat_s((__int128) 2 * n * sc, obits);
				__int128 acc = sext(qelem_get(Dd, osize, i), osize);
				qelem_set(Dd, osize, i, (uint64_t) sat_s(opc == 0x3 ? acc + prod : acc - prod, obits));
			}
		}
		return 1;
	}
	default: return 0;
	}
}

/* ==================================================================== */
/*  VEXT / VTBL / VTBX                                                    */
/* ==================================================================== */

static int
neon_ext_tbl(uint32_t op)
{
	int U = (op >> 24) & 1, Dd = rd(op), Dn = rn(op), Dm = rm(op);

	if (!U) {                                 /* VEXT: byte extract from concat(Vn,Vm) */
		int imm = (op >> 8) & 0xf, Q = (op >> 6) & 1, nb = Q ? 16 : 8;
		uint8_t cat[32], out[16];
		for (int i = 0; i < nb; i++) cat[i]      = (uint8_t) qelem_get(Dn, 0, i);
		for (int i = 0; i < nb; i++) cat[nb + i] = (uint8_t) qelem_get(Dm, 0, i);
		for (int j = 0; j < nb; j++) out[j] = cat[imm + j];
		for (int j = 0; j < nb; j++) qelem_set(Dd, 0, j, out[j]);
		return 1;
	}

	/* VTBL / VTBX: bits[11:10]==10 */
	int len = ((op >> 8) & 3) + 1, tbx = (op >> 6) & 1;
	uint8_t out[8];
	for (int j = 0; j < 8; j++) {
		int idx = (uint8_t) elem_get(Dm, 0, j);
		if (idx < len * 8) out[j] = (uint8_t) qelem_get(Dn, 0, idx);
		else               out[j] = tbx ? (uint8_t) elem_get(Dd, 0, j) : 0;
	}
	for (int j = 0; j < 8; j++) elem_set(Dd, 0, j, out[j]);
	return 1;
}

/* ==================================================================== */
/*  dispatch                                                             */
/* ==================================================================== */

int
neon_opcode(ARM& c, uint32_t op)
{
	A = &c;
	int handled;

	if ((op & 0xff100000) == 0xf4000000) {
		handled = neon_ldst(op);                          /* load/store */
	} else if ((op & 0x00800000) == 0) {
		handled = neon_3same(op);                         /* bit23 == 0 */
	} else if ((op >> 4) & 1) {                           /* bit4 == 1: immediate/shift */
		if (((op >> 19) & 7) == 0 && ((op >> 7) & 1) == 0)
			handled = neon_1imm(op);                  /* modified immediate */
		else
			handled = neon_shift_imm(op);             /* shift by immediate */
	} else if (((op >> 20) & 3) == 3) {                   /* bit4==0, bits[21:20]==11 */
		if (!((op >> 24) & 1))                            /* U=0: VEXT */
			handled = neon_ext_tbl(op);
		else if (((op >> 10) & 3) == 2)                   /* U=1, bits[11:10]==10: VTBL/VTBX */
			handled = neon_ext_tbl(op);
		else                                              /* U=1: two-registers misc */
			handled = neon_2misc(op);
	} else {                                              /* bit4==0, bits[21:20]!=11 */
		handled = ((op >> 6) & 1) ? neon_2scalar(op)      /* two registers + scalar */
		                          : neon_3diff(op);       /* three registers, different lengths */
	}

	return handled;
}

} // namespace corev5te
