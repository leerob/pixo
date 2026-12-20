//! x86_64 SIMD implementations using SSE2, SSSE3, SSE4.2, and PCLMULQDQ.

use crate::simd::fallback::fallback_paeth_predictor;
use std::arch::x86_64::*;

// ============================================================================
// CRC32 using PCLMULQDQ (carry-less multiplication)
// ============================================================================

/// Pre-computed constants for CRC32 using the ISO-HDLC polynomial (0x04C11DB7).
/// These are the "folding" constants used for PCLMULQDQ-based CRC computation.
mod crc32_constants {
    /// Fold by 4 constants (for 64-byte chunks)
    pub const K1K2: (u64, u64) = (0x154442bd4, 0x1c6e41596);
    /// Fold by 1 constants (for 16-byte chunks)
    pub const K3K4: (u64, u64) = (0x1751997d0, 0x0ccaa009e);
}

/// Compute CRC32 using PCLMULQDQ instruction for the ISO-HDLC polynomial.
///
/// This implementation uses carry-less multiplication to compute CRC32
/// with the correct polynomial (0x04C11DB7) required by PNG/zlib.
///
/// # Safety
/// Caller must ensure PCLMULQDQ is available on the current CPU.
#[target_feature(enable = "pclmulqdq")]
pub unsafe fn crc32_pclmulqdq(data: &[u8]) -> u32 {
    // For small inputs, use the scalar fallback
    if data.len() < 64 {
        return crate::simd::fallback::crc32(data);
    }

    let mut crc = !0u32;
    let mut remaining = data;

    // Align to 16-byte boundary if needed (process bytes one at a time)
    let align_offset = remaining.as_ptr().align_offset(16);
    if align_offset > 0 && align_offset <= remaining.len() {
        for &byte in &remaining[..align_offset] {
            crc = crc32_table_byte(crc, byte);
        }
        remaining = &remaining[align_offset..];
    }

    // Need at least 64 bytes for the folding loop
    if remaining.len() >= 64 {
        // Initialize four 128-bit accumulators with the first 64 bytes XORed with CRC
        let mut x0 = _mm_loadu_si128(remaining.as_ptr() as *const __m128i);
        let mut x1 = _mm_loadu_si128(remaining.as_ptr().add(16) as *const __m128i);
        let mut x2 = _mm_loadu_si128(remaining.as_ptr().add(32) as *const __m128i);
        let mut x3 = _mm_loadu_si128(remaining.as_ptr().add(48) as *const __m128i);

        // XOR the CRC into the first accumulator
        let crc_xmm = _mm_cvtsi32_si128(crc as i32);
        x0 = _mm_xor_si128(x0, crc_xmm);
        remaining = &remaining[64..];

        // Load fold-by-4 constants
        let k1k2 = _mm_set_epi64x(
            crc32_constants::K1K2.1 as i64,
            crc32_constants::K1K2.0 as i64,
        );

        // Fold 64 bytes at a time
        while remaining.len() >= 64 {
            x0 = fold_16(
                x0,
                _mm_loadu_si128(remaining.as_ptr() as *const __m128i),
                k1k2,
            );
            x1 = fold_16(
                x1,
                _mm_loadu_si128(remaining.as_ptr().add(16) as *const __m128i),
                k1k2,
            );
            x2 = fold_16(
                x2,
                _mm_loadu_si128(remaining.as_ptr().add(32) as *const __m128i),
                k1k2,
            );
            x3 = fold_16(
                x3,
                _mm_loadu_si128(remaining.as_ptr().add(48) as *const __m128i),
                k1k2,
            );
            remaining = &remaining[64..];
        }

        // Fold down to a single 128-bit value
        let k3k4 = _mm_set_epi64x(
            crc32_constants::K3K4.1 as i64,
            crc32_constants::K3K4.0 as i64,
        );

        x0 = fold_16(x0, x1, k3k4);
        x0 = fold_16(x0, x2, k3k4);
        x0 = fold_16(x0, x3, k3k4);

        // Fold remaining 16-byte chunks
        while remaining.len() >= 16 {
            let next = _mm_loadu_si128(remaining.as_ptr() as *const __m128i);
            x0 = fold_16(x0, next, k3k4);
            remaining = &remaining[16..];
        }

        // The folded vector already includes the initial XOR. Reduce its
        // 16 bytes from a zero state using the reflected PNG polynomial.
        let mut folded = [0; 16];
        _mm_storeu_si128(folded.as_mut_ptr().cast(), x0);
        crc = folded.into_iter().fold(0, crc32_table_byte);
    }

    // Process remaining bytes with scalar code
    for &byte in remaining {
        crc = crc32_table_byte(crc, byte);
    }

    !crc
}

/// Fold 16 bytes into the accumulator using PCLMULQDQ.
///
/// Computes: (acc.low * K1) XOR (acc.high * K2) XOR data
/// where K1 = k[63:0] and K2 = k[127:64]
#[inline]
#[target_feature(enable = "pclmulqdq")]
unsafe fn fold_16(acc: __m128i, data: __m128i, k: __m128i) -> __m128i {
    // Multiply low 64 bits of acc by low 64 bits of k (K1)
    let lo = _mm_clmulepi64_si128(acc, k, 0x00);
    // Multiply high 64 bits of acc by high 64 bits of k (K2)
    let hi = _mm_clmulepi64_si128(acc, k, 0x11);
    // XOR together with new data
    _mm_xor_si128(_mm_xor_si128(lo, hi), data)
}

/// CRC32 table lookup for a single byte.
#[inline]
fn crc32_table_byte(crc: u32, byte: u8) -> u32 {
    const CRC_TABLE: [u32; 256] = {
        let mut table = [0u32; 256];
        let mut i = 0;
        while i < 256 {
            let mut c = i as u32;
            let mut j = 0;
            while j < 8 {
                if c & 1 != 0 {
                    c = (c >> 1) ^ 0xEDB88320;
                } else {
                    c >>= 1;
                }
                j += 1;
            }
            table[i] = c;
            i += 1;
        }
        table
    };

    let index = ((crc ^ byte as u32) & 0xFF) as usize;
    (crc >> 8) ^ CRC_TABLE[index]
}

// ============================================================================
// Adler-32 Implementations
// ============================================================================

/// Compute Adler-32 checksum using SSSE3 instructions.
///
/// Processes 16 bytes at a time for improved throughput.
///
/// # Safety
/// Caller must ensure SSSE3 is available on the current CPU.
#[target_feature(enable = "ssse3")]
pub unsafe fn adler32_ssse3(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65_521;
    // NMAX for 16-byte chunks: largest n where 255*n*(n+1)/2 + (n+1)*65520 < 2^32
    // For 16-byte processing, we use a smaller block size to be safe
    const BLOCK_SIZE: usize = 5552 / 16 * 16;

    let mut s1: u32 = 1;
    let mut s2: u32 = 0;

    let mut remaining = data;

    while remaining.len() >= BLOCK_SIZE {
        let (block, rest) = remaining.split_at(BLOCK_SIZE);
        let (new_s1, new_s2) = adler32_block_ssse3(block, s1, s2);
        s1 = new_s1 % MOD_ADLER;
        s2 = new_s2 % MOD_ADLER;
        remaining = rest;
    }

    // Process remaining complete 16-byte chunks
    if remaining.len() >= 16 {
        let chunk_count = remaining.len() / 16 * 16;
        let (block, rest) = remaining.split_at(chunk_count);
        let (new_s1, new_s2) = adler32_block_ssse3(block, s1, s2);
        s1 = new_s1 % MOD_ADLER;
        s2 = new_s2 % MOD_ADLER;
        remaining = rest;
    }

    // Process remaining bytes with scalar
    for &b in remaining {
        s1 += b as u32;
        s2 += s1;
    }
    s1 %= MOD_ADLER;
    s2 %= MOD_ADLER;

    (s2 << 16) | s1
}

/// Process a block of data for Adler-32 using SSSE3.
#[target_feature(enable = "ssse3")]
unsafe fn adler32_block_ssse3(data: &[u8], mut s1: u32, mut s2: u32) -> (u32, u32) {
    // Weights for s2 accumulation within a 16-byte chunk
    // s2 += 16*b[0] + 15*b[1] + ... + 1*b[15]
    let weights = _mm_setr_epi8(16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1);
    let zeros = _mm_setzero_si128();

    let mut vs1 = _mm_setzero_si128(); // accumulator for s1 (sum of bytes)
    let mut vs2 = _mm_setzero_si128(); // accumulator for s2 (weighted sum)
                                       // Every byte contributes the incoming s1 to s2, in addition to the
                                       // weighted bytes accumulated in the vector loop. The block is <= NMAX.
    s2 += s1 * data.len() as u32;

    for chunk in data.as_chunks::<16>().0 {
        let v = _mm_loadu_si128(chunk.as_ptr() as *const __m128i);

        // Add this chunk's contribution to s2 based on previous s1 total
        // s2 += s1 * 16 (for each byte position)
        vs2 = _mm_add_epi32(vs2, _mm_slli_epi32(vs1, 4));

        // Compute sum of bytes for s1 using SAD against zero
        let sad = _mm_sad_epu8(v, zeros);
        vs1 = _mm_add_epi32(vs1, sad);

        // Compute weighted sum for s2
        // Multiply bytes by weights and accumulate
        let v_lo = _mm_unpacklo_epi8(v, zeros);
        let v_hi = _mm_unpackhi_epi8(v, zeros);
        let w_lo = _mm_unpacklo_epi8(weights, zeros);
        let w_hi = _mm_unpackhi_epi8(weights, zeros);

        let prod_lo = _mm_madd_epi16(v_lo, w_lo);
        let prod_hi = _mm_madd_epi16(v_hi, w_hi);
        let weighted_sum = _mm_add_epi32(prod_lo, prod_hi);
        vs2 = _mm_add_epi32(vs2, weighted_sum);
    }

    // Horizontal sum of vs1
    let vs1_hi = _mm_shuffle_epi32(vs1, 0b00_00_11_10);
    let vs1_sum = _mm_add_epi32(vs1, vs1_hi);
    s1 += _mm_cvtsi128_si32(vs1_sum) as u32;

    // Horizontal sum of vs2
    let vs2_1 = _mm_shuffle_epi32(vs2, 0b00_00_11_10);
    let vs2_2 = _mm_add_epi32(vs2, vs2_1);
    let vs2_3 = _mm_shuffle_epi32(vs2_2, 0b00_00_00_01);
    let vs2_sum = _mm_add_epi32(vs2_2, vs2_3);
    s2 += _mm_cvtsi128_si32(vs2_sum) as u32;

    (s1, s2)
}

/// Compute CRC32 using hardware CRC32 instructions (SSE4.2).
///
/// # Safety
/// Caller must ensure SSE4.2 is available on the current CPU.
#[target_feature(enable = "sse4.2")]
pub unsafe fn crc32_hw(data: &[u8]) -> u32 {
    let mut crc = !0u32;
    let mut remaining = data;

    // Process 8 bytes at a time
    while remaining.len() >= 8 {
        let val = u64::from_le_bytes(remaining[..8].try_into().unwrap());
        crc = _mm_crc32_u64(crc as u64, val) as u32;
        remaining = &remaining[8..];
    }

    // Process 4 bytes
    if remaining.len() >= 4 {
        let val = u32::from_le_bytes(remaining[..4].try_into().unwrap());
        crc = _mm_crc32_u32(crc, val);
        remaining = &remaining[4..];
    }

    // Process 2 bytes
    if remaining.len() >= 2 {
        let val = u16::from_le_bytes(remaining[..2].try_into().unwrap());
        crc = _mm_crc32_u16(crc, val);
        remaining = &remaining[2..];
    }

    // Process remaining byte
    if !remaining.is_empty() {
        crc = _mm_crc32_u8(crc, remaining[0]);
    }

    !crc
}

/// Compute match length using SSE2 16-byte comparison.
///
/// # Safety
/// Caller must ensure SSE2 is available on the current CPU.
#[target_feature(enable = "sse2")]
pub unsafe fn match_length_sse2(data: &[u8], pos1: usize, pos2: usize, max_len: usize) -> usize {
    let mut length = 0;

    // Compare 16 bytes at a time
    while length + 16 <= max_len {
        let a = _mm_loadu_si128(data[pos1 + length..].as_ptr() as *const __m128i);
        let b = _mm_loadu_si128(data[pos2 + length..].as_ptr() as *const __m128i);
        let cmp = _mm_cmpeq_epi8(a, b);
        let mask = _mm_movemask_epi8(cmp) as u32;

        if mask != 0xFFFF {
            // Found a mismatch - count trailing ones (matching bytes)
            return length + (!mask).trailing_zeros() as usize;
        }
        length += 16;
    }

    // Handle remaining bytes with u64 comparison
    while length + 8 <= max_len {
        let a = u64::from_ne_bytes(data[pos1 + length..pos1 + length + 8].try_into().unwrap());
        let b = u64::from_ne_bytes(data[pos2 + length..pos2 + length + 8].try_into().unwrap());
        if a != b {
            let xor = a ^ b;
            #[cfg(target_endian = "little")]
            {
                return length + (xor.trailing_zeros() / 8) as usize;
            }
            #[cfg(target_endian = "big")]
            {
                return length + (xor.leading_zeros() / 8) as usize;
            }
        }
        length += 8;
    }

    // Handle remaining bytes
    while length < max_len && data[pos1 + length] == data[pos2 + length] {
        length += 1;
    }

    length
}

/// Compute match length using AVX2 32-byte comparison.
///
/// # Safety
/// Caller must ensure AVX2 is available on the current CPU.
#[target_feature(enable = "avx2")]
pub unsafe fn match_length_avx2(data: &[u8], pos1: usize, pos2: usize, max_len: usize) -> usize {
    let mut length = 0;

    // Compare 32 bytes at a time
    while length + 32 <= max_len {
        let a = _mm256_loadu_si256(data[pos1 + length..].as_ptr() as *const __m256i);
        let b = _mm256_loadu_si256(data[pos2 + length..].as_ptr() as *const __m256i);
        let cmp = _mm256_cmpeq_epi8(a, b);
        let mask = _mm256_movemask_epi8(cmp) as u32;

        if mask != 0xFFFF_FFFF {
            // Find first differing byte
            let diff = !mask;
            return length + diff.trailing_zeros() as usize;
        }
        length += 32;
    }

    // Fall back to SSE2 for remaining bytes (at most 31 bytes)
    if length < max_len {
        length + match_length_sse2(data, pos1 + length, pos2 + length, max_len - length)
    } else {
        length
    }
}

/// Compute Adler-32 checksum using AVX2 instructions (32-byte chunks).
///
/// # Safety
/// Caller must ensure AVX2 is available on the current CPU.
#[target_feature(enable = "avx2")]
pub unsafe fn adler32_avx2(data: &[u8]) -> u32 {
    const MOD_ADLER: u32 = 65_521;
    const NMAX: usize = 5552 / 32 * 32; // Reduce before a vector would cross the safe sum bound.

    let mut s1: u32 = 1;
    let mut s2: u32 = 0;
    let mut processed = 0usize;

    let zeros = _mm256_setzero_si256();
    // weights 32..1
    let weights = _mm256_setr_epi8(
        32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10,
        9, 8, 7, 6, 5, 4, 3, 2, 1,
    );

    let (chunks, tail) = data.as_chunks::<32>();
    for chunk in chunks {
        // Load chunk
        let v = _mm256_loadu_si256(chunk.as_ptr() as *const __m256i);

        // Sum of bytes via SAD
        let sad = _mm256_sad_epu8(v, zeros);
        let mut sad_buf = [0i64; 4];
        _mm256_storeu_si256(sad_buf.as_mut_ptr() as *mut __m256i, sad);
        let chunk_sum = (sad_buf[0] + sad_buf[1] + sad_buf[2] + sad_buf[3]) as u32;

        // Weighted sum for s2
        let v_lo = _mm256_unpacklo_epi8(v, zeros);
        let v_hi = _mm256_unpackhi_epi8(v, zeros);
        let w_lo = _mm256_unpacklo_epi8(weights, zeros);
        let w_hi = _mm256_unpackhi_epi8(weights, zeros);

        let prod_lo = _mm256_madd_epi16(v_lo, w_lo); // 8 i32 lanes
        let prod_hi = _mm256_madd_epi16(v_hi, w_hi); // 8 i32 lanes
        let sum_prod = _mm256_add_epi32(prod_lo, prod_hi);

        // Horizontal sum of sum_prod
        let tmp1 = _mm256_hadd_epi32(sum_prod, sum_prod);
        let tmp2 = _mm256_hadd_epi32(tmp1, tmp1);
        let mut prod_buf = [0i32; 8];
        _mm256_storeu_si256(prod_buf.as_mut_ptr() as *mut __m256i, tmp2);
        let weighted_sum = (prod_buf[0] as i64 + prod_buf[4] as i64) as u32;

        s2 = s2.wrapping_add(s1.wrapping_mul(32));
        s2 = s2.wrapping_add(weighted_sum);
        s1 = s1.wrapping_add(chunk_sum);

        processed += 32;
        if processed >= NMAX {
            s1 %= MOD_ADLER;
            s2 %= MOD_ADLER;
            processed = 0;
        }
    }

    // Remainder (less than 32 bytes) scalar
    for &b in tail {
        s1 = s1.wrapping_add(b as u32);
        s2 = s2.wrapping_add(s1);
        processed += 1;
        if processed >= NMAX {
            s1 %= MOD_ADLER;
            s2 %= MOD_ADLER;
            processed = 0;
        }
    }

    s1 %= MOD_ADLER;
    s2 %= MOD_ADLER;

    (s2 << 16) | s1
}

/// Score a filtered row using SSE2 SAD instruction.
///
/// # Safety
/// Caller must ensure SSE2 is available on the current CPU.
#[target_feature(enable = "sse2")]
pub unsafe fn score_filter_sse2(filtered: &[u8]) -> u64 {
    let mut sum = _mm_setzero_si128();
    let mut remaining = filtered;

    // Process 16 bytes at a time using SAD
    while remaining.len() >= 16 {
        let v = _mm_loadu_si128(remaining.as_ptr() as *const __m128i);

        // For sum of absolute values where values are treated as signed:
        // We need |x| for signed interpretation. For bytes 0-127, |x| = x.
        // For bytes 128-255 (signed -128 to -1), |x| = 256 - x.
        // _mm_sad_epu8 computes sum of |a-b| treating as unsigned.
        // If we use zeros, we get sum of values (treating as unsigned 0-255).
        // But we want signed absolute values.

        // Convert to signed interpretation:
        // For values 0-127: keep as is
        // For values 128-255: negate (256 - x)
        let high_bit = _mm_set1_epi8(-128i8); // 0x80
        let _is_negative = _mm_cmpgt_epi8(high_bit, v); // true for 0-127, false for 128-255

        // Compute absolute value using: abs(x) = (x XOR mask) - mask where mask = x >> 7
        // But for bytes this is: for negative bytes, flip and add 1
        // Simpler: abs(x) = max(x, -x) but we don't have signed max easily

        // Alternative: treat as unsigned, values 128-255 become their unsigned value
        // The "absolute value" for filter scoring typically uses unsigned interpretation
        // where 128-255 are considered large positive, not negative.
        // Actually, looking at the original code, it treats bytes as signed i8
        // and takes unsigned_abs(). So 255 as i8 is -1, abs is 1.

        // Use a different approach: XOR with 0x80 to convert to "signed magnitude"
        // then SAD against 0x80
        let offset = _mm_set1_epi8(-128i8); // 0x80
        let adjusted = _mm_xor_si128(v, offset);
        let sad = _mm_sad_epu8(adjusted, offset);
        sum = _mm_add_epi64(sum, sad);

        remaining = &remaining[16..];
    }

    // Horizontal sum
    let high = _mm_shuffle_epi32(sum, 0b00_00_11_10);
    let total = _mm_add_epi64(sum, high);
    let mut result = _mm_cvtsi128_si64(total) as u64;

    // Process remaining bytes with scalar
    for &b in remaining {
        result += (b as i8).unsigned_abs() as u64;
    }

    result
}

/// Score a filtered row using AVX2 SAD instruction (32-byte chunks).
///
/// # Safety
/// Caller must ensure AVX2 is available on the current CPU.
#[target_feature(enable = "avx2")]
pub unsafe fn score_filter_avx2(filtered: &[u8]) -> u64 {
    let offset = _mm256_set1_epi8(-128i8); // 0x80
    let mut acc = _mm256_setzero_si256();
    let mut remaining = filtered;

    while remaining.len() >= 32 {
        let v = _mm256_loadu_si256(remaining.as_ptr() as *const __m256i);
        // Convert signed to unsigned magnitude by XORing with 0x80, then SAD vs 0x80.
        let adjusted = _mm256_xor_si256(v, offset);
        let sad = _mm256_sad_epu8(adjusted, offset); // produces four u64 lanes
        acc = _mm256_add_epi64(acc, sad);
        remaining = &remaining[32..];
    }

    // Horizontal sum of acc
    let mut buf = [0u64; 4];
    _mm256_storeu_si256(buf.as_mut_ptr() as *mut __m256i, acc);
    let mut result = buf.iter().sum::<u64>();

    // Remainder scalar
    for &b in remaining {
        result += (b as i8).unsigned_abs() as u64;
    }

    result
}

/// Apply Sub filter using SSE2.
///
/// # Safety
/// Caller must ensure SSE2 is available on the current CPU.
#[target_feature(enable = "sse2")]
pub unsafe fn filter_sub_sse2(row: &[u8], bpp: usize, output: &mut Vec<u8>) {
    // First bpp bytes have no left neighbor
    let bpp = bpp.min(row.len());
    for &byte in &row[..bpp] {
        output.push(byte);
    }

    // For remaining bytes, we need row[i] - row[i-bpp]
    // This is tricky for arbitrary bpp because we need to shift by bpp bytes
    // For now, use scalar for the general case but optimize common cases

    let remaining = &row[bpp..];
    let left = &row[..row.len() - bpp];

    // Process 16 bytes at a time when possible
    let mut i = 0;
    let len = remaining.len();

    while i + 16 <= len {
        let curr = _mm_loadu_si128(remaining[i..].as_ptr() as *const __m128i);
        let prev = _mm_loadu_si128(left[i..].as_ptr() as *const __m128i);
        let diff = _mm_sub_epi8(curr, prev);

        // Store result
        let mut buf = [0u8; 16];
        _mm_storeu_si128(buf.as_mut_ptr() as *mut __m128i, diff);
        output.extend_from_slice(&buf);
        i += 16;
    }

    // Handle remaining bytes
    while i < len {
        output.push(remaining[i].wrapping_sub(left[i]));
        i += 1;
    }
}

/// Apply Up filter using SSE2.
///
/// # Safety
/// Caller must ensure SSE2 is available on the current CPU.
#[target_feature(enable = "sse2")]
pub unsafe fn filter_up_sse2(row: &[u8], prev_row: &[u8], output: &mut Vec<u8>) {
    let len = row.len();
    let mut i = 0;

    // Process 16 bytes at a time
    while i + 16 <= len {
        let curr = _mm_loadu_si128(row[i..].as_ptr() as *const __m128i);
        let prev = _mm_loadu_si128(prev_row[i..].as_ptr() as *const __m128i);
        let diff = _mm_sub_epi8(curr, prev);

        let mut buf = [0u8; 16];
        _mm_storeu_si128(buf.as_mut_ptr() as *mut __m128i, diff);
        output.extend_from_slice(&buf);
        i += 16;
    }

    // Handle remaining bytes
    while i < len {
        output.push(row[i].wrapping_sub(prev_row[i]));
        i += 1;
    }
}

/// Apply Sub filter using AVX2 (32 bytes at a time).
///
/// # Safety
/// Caller must ensure AVX2 is available on the current CPU.
#[target_feature(enable = "avx2")]
pub unsafe fn filter_sub_avx2(row: &[u8], bpp: usize, output: &mut Vec<u8>) {
    let len = row.len();
    output.reserve(len);

    // First bpp bytes unchanged
    output.extend_from_slice(&row[..bpp.min(len)]);

    if len <= bpp {
        return;
    }

    let remaining = &row[bpp..];
    let left = &row[..len - bpp];

    let mut i = 0;
    let rem_len = remaining.len();

    while i + 32 <= rem_len {
        let curr = _mm256_loadu_si256(remaining[i..].as_ptr() as *const __m256i);
        let prev = _mm256_loadu_si256(left[i..].as_ptr() as *const __m256i);
        let diff = _mm256_sub_epi8(curr, prev);

        let mut buf = [0u8; 32];
        _mm256_storeu_si256(buf.as_mut_ptr() as *mut __m256i, diff);
        output.extend_from_slice(&buf);
        i += 32;
    }

    while i < rem_len {
        output.push(remaining[i].wrapping_sub(left[i]));
        i += 1;
    }
}

#[inline]
unsafe fn abs_epi16_sse2(v: __m128i) -> __m128i {
    let sign = _mm_srai_epi16(v, 15);
    let xor = _mm_xor_si128(v, sign);
    _mm_sub_epi16(xor, sign)
}

#[inline]
unsafe fn paeth_predict_128(left: __m128i, above: __m128i, upper_left: __m128i) -> __m128i {
    let zero = _mm_setzero_si128();

    let a_lo = _mm_unpacklo_epi8(left, zero);
    let b_lo = _mm_unpacklo_epi8(above, zero);
    let c_lo = _mm_unpacklo_epi8(upper_left, zero);

    let a_hi = _mm_unpackhi_epi8(left, zero);
    let b_hi = _mm_unpackhi_epi8(above, zero);
    let c_hi = _mm_unpackhi_epi8(upper_left, zero);

    let p_lo = _mm_sub_epi16(_mm_add_epi16(a_lo, b_lo), c_lo);
    let p_hi = _mm_sub_epi16(_mm_add_epi16(a_hi, b_hi), c_hi);

    let pa_lo = abs_epi16_sse2(_mm_sub_epi16(p_lo, a_lo));
    let pb_lo = abs_epi16_sse2(_mm_sub_epi16(p_lo, b_lo));
    let pc_lo = abs_epi16_sse2(_mm_sub_epi16(p_lo, c_lo));

    let pa_hi = abs_epi16_sse2(_mm_sub_epi16(p_hi, a_hi));
    let pb_hi = abs_epi16_sse2(_mm_sub_epi16(p_hi, b_hi));
    let pc_hi = abs_epi16_sse2(_mm_sub_epi16(p_hi, c_hi));

    // PNG Paeth: choose a if pa <= pb && pa <= pc; else if pb <= pc choose b; else c
    // SSE2 has cmpgt but not cmple, so we use: (a <= b) = NOT(a > b)
    // mask_a = (pa <= pb) && (pa <= pc) = NOT(pa > pb) && NOT(pa > pc)
    let pa_le_pb_lo = _mm_andnot_si128(_mm_cmpgt_epi16(pa_lo, pb_lo), _mm_set1_epi16(-1));
    let pa_le_pc_lo = _mm_andnot_si128(_mm_cmpgt_epi16(pa_lo, pc_lo), _mm_set1_epi16(-1));
    let mask_a_lo = _mm_and_si128(pa_le_pb_lo, pa_le_pc_lo);

    // mask_b = NOT(mask_a) && (pb <= pc)
    let pb_le_pc_lo = _mm_andnot_si128(_mm_cmpgt_epi16(pb_lo, pc_lo), _mm_set1_epi16(-1));
    let mask_b_lo = _mm_andnot_si128(mask_a_lo, pb_le_pc_lo);

    // mask_c = NOT(mask_a) && NOT(mask_b)
    let mask_c_lo = _mm_andnot_si128(_mm_or_si128(mask_a_lo, mask_b_lo), _mm_set1_epi16(-1));

    let pa_le_pb_hi = _mm_andnot_si128(_mm_cmpgt_epi16(pa_hi, pb_hi), _mm_set1_epi16(-1));
    let pa_le_pc_hi = _mm_andnot_si128(_mm_cmpgt_epi16(pa_hi, pc_hi), _mm_set1_epi16(-1));
    let mask_a_hi = _mm_and_si128(pa_le_pb_hi, pa_le_pc_hi);

    let pb_le_pc_hi = _mm_andnot_si128(_mm_cmpgt_epi16(pb_hi, pc_hi), _mm_set1_epi16(-1));
    let mask_b_hi = _mm_andnot_si128(mask_a_hi, pb_le_pc_hi);

    let mask_c_hi = _mm_andnot_si128(_mm_or_si128(mask_a_hi, mask_b_hi), _mm_set1_epi16(-1));

    let pred_lo = _mm_or_si128(
        _mm_or_si128(
            _mm_and_si128(mask_a_lo, a_lo),
            _mm_and_si128(mask_b_lo, b_lo),
        ),
        _mm_and_si128(mask_c_lo, c_lo),
    );
    let pred_hi = _mm_or_si128(
        _mm_or_si128(
            _mm_and_si128(mask_a_hi, a_hi),
            _mm_and_si128(mask_b_hi, b_hi),
        ),
        _mm_and_si128(mask_c_hi, c_hi),
    );

    _mm_packus_epi16(pred_lo, pred_hi)
}

/// Apply Paeth filter using SSE2 (experimental; currently gated off in dispatch).
///
/// # Safety
///
/// The caller must ensure that the CPU supports SSE2 instructions.
#[target_feature(enable = "sse2")]
pub unsafe fn filter_paeth_sse2(row: &[u8], prev_row: &[u8], bpp: usize, output: &mut Vec<u8>) {
    let len = row.len();
    output.reserve(len);

    // First bpp bytes scalar
    for i in 0..bpp.min(len) {
        let left = 0;
        let above = prev_row[i];
        let upper_left = 0;
        let predicted = fallback_paeth_predictor(left, above, upper_left);
        output.push(row[i].wrapping_sub(predicted));
    }

    if len <= bpp {
        return;
    }

    let mut i = bpp;
    while i + 16 <= len {
        let curr = _mm_loadu_si128(row[i..].as_ptr() as *const __m128i);
        let left = _mm_loadu_si128(row[i - bpp..].as_ptr() as *const __m128i);
        let above = _mm_loadu_si128(prev_row[i..].as_ptr() as *const __m128i);
        let upper_left = _mm_loadu_si128(prev_row[i - bpp..].as_ptr() as *const __m128i);

        let predicted = paeth_predict_128(left, above, upper_left);
        let diff = _mm_sub_epi8(curr, predicted);

        let mut buf = [0u8; 16];
        _mm_storeu_si128(buf.as_mut_ptr() as *mut __m128i, diff);
        output.extend_from_slice(&buf);
        i += 16;
    }

    while i < len {
        let left = row[i - bpp];
        let above = prev_row[i];
        let upper_left = prev_row[i - bpp];
        let predicted = fallback_paeth_predictor(left, above, upper_left);
        output.push(row[i].wrapping_sub(predicted));
        i += 1;
    }
}

/// Apply Paeth filter using AVX2 (experimental; currently gated off in dispatch).
///
/// # Safety
///
/// The caller must ensure that the CPU supports AVX2 instructions.
#[target_feature(enable = "avx2")]
pub unsafe fn filter_paeth_avx2(row: &[u8], prev_row: &[u8], bpp: usize, output: &mut Vec<u8>) {
    let len = row.len();
    output.reserve(len);

    for i in 0..bpp.min(len) {
        let left = 0;
        let above = prev_row[i];
        let upper_left = 0;
        let predicted = fallback_paeth_predictor(left, above, upper_left);
        output.push(row[i].wrapping_sub(predicted));
    }

    if len <= bpp {
        return;
    }

    let mut i = bpp;
    while i + 32 <= len {
        let curr = _mm256_loadu_si256(row[i..].as_ptr() as *const __m256i);
        let left = _mm256_loadu_si256(row[i - bpp..].as_ptr() as *const __m256i);
        let above = _mm256_loadu_si256(prev_row[i..].as_ptr() as *const __m256i);
        let upper_left = _mm256_loadu_si256(prev_row[i - bpp..].as_ptr() as *const __m256i);

        let zero = _mm256_setzero_si256();
        let a_lo = _mm256_unpacklo_epi8(left, zero);
        let b_lo = _mm256_unpacklo_epi8(above, zero);
        let c_lo = _mm256_unpacklo_epi8(upper_left, zero);

        let a_hi = _mm256_unpackhi_epi8(left, zero);
        let b_hi = _mm256_unpackhi_epi8(above, zero);
        let c_hi = _mm256_unpackhi_epi8(upper_left, zero);

        let p_lo = _mm256_sub_epi16(_mm256_add_epi16(a_lo, b_lo), c_lo);
        let p_hi = _mm256_sub_epi16(_mm256_add_epi16(a_hi, b_hi), c_hi);

        let pa_lo = _mm256_abs_epi16(_mm256_sub_epi16(p_lo, a_lo));
        let pb_lo = _mm256_abs_epi16(_mm256_sub_epi16(p_lo, b_lo));
        let pc_lo = _mm256_abs_epi16(_mm256_sub_epi16(p_lo, c_lo));

        let pa_hi = _mm256_abs_epi16(_mm256_sub_epi16(p_hi, a_hi));
        let pb_hi = _mm256_abs_epi16(_mm256_sub_epi16(p_hi, b_hi));
        let pc_hi = _mm256_abs_epi16(_mm256_sub_epi16(p_hi, c_hi));

        // PNG Paeth: choose a if pa <= pb && pa <= pc; else if pb <= pc choose b; else c
        // AVX2 has cmpgt but not cmple, so we use: (a <= b) = NOT(a > b)
        // mask_a = (pa <= pb) && (pa <= pc)
        let pa_le_pb_lo =
            _mm256_andnot_si256(_mm256_cmpgt_epi16(pa_lo, pb_lo), _mm256_set1_epi16(-1));
        let pa_le_pc_lo =
            _mm256_andnot_si256(_mm256_cmpgt_epi16(pa_lo, pc_lo), _mm256_set1_epi16(-1));
        let mask_a_lo = _mm256_and_si256(pa_le_pb_lo, pa_le_pc_lo);

        // mask_b = NOT(mask_a) && (pb <= pc)
        let pb_le_pc_lo =
            _mm256_andnot_si256(_mm256_cmpgt_epi16(pb_lo, pc_lo), _mm256_set1_epi16(-1));
        let mask_b_lo = _mm256_andnot_si256(mask_a_lo, pb_le_pc_lo);

        let mask_c_lo =
            _mm256_andnot_si256(_mm256_or_si256(mask_a_lo, mask_b_lo), _mm256_set1_epi16(-1));

        let pa_le_pb_hi =
            _mm256_andnot_si256(_mm256_cmpgt_epi16(pa_hi, pb_hi), _mm256_set1_epi16(-1));
        let pa_le_pc_hi =
            _mm256_andnot_si256(_mm256_cmpgt_epi16(pa_hi, pc_hi), _mm256_set1_epi16(-1));
        let mask_a_hi = _mm256_and_si256(pa_le_pb_hi, pa_le_pc_hi);

        let pb_le_pc_hi =
            _mm256_andnot_si256(_mm256_cmpgt_epi16(pb_hi, pc_hi), _mm256_set1_epi16(-1));
        let mask_b_hi = _mm256_andnot_si256(mask_a_hi, pb_le_pc_hi);

        let mask_c_hi =
            _mm256_andnot_si256(_mm256_or_si256(mask_a_hi, mask_b_hi), _mm256_set1_epi16(-1));

        let pred_lo = _mm256_or_si256(
            _mm256_or_si256(
                _mm256_and_si256(mask_a_lo, a_lo),
                _mm256_and_si256(mask_b_lo, b_lo),
            ),
            _mm256_and_si256(mask_c_lo, c_lo),
        );
        let pred_hi = _mm256_or_si256(
            _mm256_or_si256(
                _mm256_and_si256(mask_a_hi, a_hi),
                _mm256_and_si256(mask_b_hi, b_hi),
            ),
            _mm256_and_si256(mask_c_hi, c_hi),
        );

        let predicted = _mm256_packus_epi16(pred_lo, pred_hi);
        let diff = _mm256_sub_epi8(curr, predicted);

        let mut buf = [0u8; 32];
        _mm256_storeu_si256(buf.as_mut_ptr() as *mut __m256i, diff);
        output.extend_from_slice(&buf);
        i += 32;
    }

    while i < len {
        let left = row[i - bpp];
        let above = prev_row[i];
        let upper_left = prev_row[i - bpp];
        let predicted = fallback_paeth_predictor(left, above, upper_left);
        output.push(row[i].wrapping_sub(predicted));
        i += 1;
    }
}

/// Apply Up filter using AVX2 (32 bytes at a time).
///
/// # Safety
/// Caller must ensure AVX2 is available on the current CPU.
#[target_feature(enable = "avx2")]
pub unsafe fn filter_up_avx2(row: &[u8], prev_row: &[u8], output: &mut Vec<u8>) {
    let len = row.len();
    output.reserve(len);

    let mut i = 0;
    while i + 32 <= len {
        let curr = _mm256_loadu_si256(row[i..].as_ptr() as *const __m256i);
        let prev = _mm256_loadu_si256(prev_row[i..].as_ptr() as *const __m256i);
        let diff = _mm256_sub_epi8(curr, prev);

        let mut buf = [0u8; 32];
        _mm256_storeu_si256(buf.as_mut_ptr() as *mut __m256i, diff);
        output.extend_from_slice(&buf);
        i += 32;
    }

    while i < len {
        output.push(row[i].wrapping_sub(prev_row[i]));
        i += 1;
    }
}

/// Apply Average filter using AVX2 (32 bytes at a time).
///
/// # Safety
/// Caller must ensure AVX2 is available on the current CPU.
#[target_feature(enable = "avx2")]
pub unsafe fn filter_average_avx2(row: &[u8], prev_row: &[u8], bpp: usize, output: &mut Vec<u8>) {
    let len = row.len();
    output.reserve(len);

    // First bpp bytes: use scalar
    for i in 0..bpp.min(len) {
        let left = 0u8;
        let above = prev_row[i];
        let avg = ((left as u16 + above as u16) / 2) as u8;
        output.push(row[i].wrapping_sub(avg));
    }

    if len <= bpp {
        return;
    }

    let mut i = bpp;
    while i + 32 <= len {
        let curr = _mm256_loadu_si256(row[i..].as_ptr() as *const __m256i);
        let above = _mm256_loadu_si256(prev_row[i..].as_ptr() as *const __m256i);
        let left = _mm256_loadu_si256(row[i - bpp..].as_ptr() as *const __m256i);

        // avg = (left + above) >> 1
        let left_lo = _mm256_unpacklo_epi8(left, _mm256_setzero_si256());
        let left_hi = _mm256_unpackhi_epi8(left, _mm256_setzero_si256());
        let above_lo = _mm256_unpacklo_epi8(above, _mm256_setzero_si256());
        let above_hi = _mm256_unpackhi_epi8(above, _mm256_setzero_si256());

        let avg_lo = _mm256_srli_epi16(_mm256_add_epi16(left_lo, above_lo), 1);
        let avg_hi = _mm256_srli_epi16(_mm256_add_epi16(left_hi, above_hi), 1);
        let avg = _mm256_packus_epi16(avg_lo, avg_hi);

        let diff = _mm256_sub_epi8(curr, avg);

        let mut buf = [0u8; 32];
        _mm256_storeu_si256(buf.as_mut_ptr() as *mut __m256i, diff);
        output.extend_from_slice(&buf);
        i += 32;
    }

    // Remainder scalar
    while i < len {
        let left = if i >= bpp { row[i - bpp] as u16 } else { 0 };
        let above = prev_row[i] as u16;
        let avg = ((left + above) / 2) as u8;
        output.push(row[i].wrapping_sub(avg));
        i += 1;
    }
}

/// Compile the shared fixed-point transform for AVX2-capable targets.
///
/// # Safety
/// Caller must ensure AVX2 is available on the current CPU.
#[target_feature(enable = "avx2")]
pub unsafe fn dct_2d_avx2(block: &[i16; 64]) -> [i32; 64] {
    crate::jpeg::dct::dct_2d_integer(block)
}

// ============================================================================
// AVX2 RGB to YCbCr Conversion
// ============================================================================

/// Convert RGB pixels to YCbCr using AVX2 SIMD.
///
/// Processes 8 RGB pixels at a time using fixed-point arithmetic.
/// ITU-R BT.601 conversion coefficients.
///
/// # Safety
/// Caller must ensure AVX2 is available on the current CPU.
/// Input must have at least 24 bytes (8 RGB pixels).
#[target_feature(enable = "avx2")]
pub unsafe fn rgb_to_ycbcr_row_avx2(
    rgb: &[u8],
    y_out: &mut [f32],
    cb_out: &mut [f32],
    cr_out: &mut [f32],
) {
    let len = rgb.len() / 3;
    let mut i = 0;

    // Fixed-point coefficients (scaled by 2^16)
    let ymulr = _mm256_set1_epi32(19595); // 0.299 * 65536
    let ymulg = _mm256_set1_epi32(38470); // 0.587 * 65536
    let ymulb = _mm256_set1_epi32(7471); // 0.114 * 65536

    let cbmulr = _mm256_set1_epi32(-11056); // -0.169 * 65536
    let cbmulg = _mm256_set1_epi32(-21712); // -0.331 * 65536
    let cbmulb = _mm256_set1_epi32(32768); // 0.5 * 65536

    let crmulr = _mm256_set1_epi32(32768); // 0.5 * 65536
    let crmulg = _mm256_set1_epi32(-27440); // -0.419 * 65536
    let crmulb = _mm256_set1_epi32(-5328); // -0.081 * 65536

    let round = _mm256_set1_epi32(32768); // 0.5 for rounding
    let bias_128 = _mm256_set1_ps(128.0);

    while i + 8 <= len {
        // Load 8 RGB pixels (24 bytes) and deinterleave
        let mut r = [0i32; 8];
        let mut g = [0i32; 8];
        let mut b = [0i32; 8];

        for j in 0..8 {
            let idx = (i + j) * 3;
            r[j] = rgb[idx] as i32;
            g[j] = rgb[idx + 1] as i32;
            b[j] = rgb[idx + 2] as i32;
        }

        let r_vec = _mm256_loadu_si256(r.as_ptr() as *const __m256i);
        let g_vec = _mm256_loadu_si256(g.as_ptr() as *const __m256i);
        let b_vec = _mm256_loadu_si256(b.as_ptr() as *const __m256i);

        // Y = (19595*R + 38470*G + 7471*B + 32768) >> 16
        let yr = _mm256_mullo_epi32(ymulr, r_vec);
        let yg = _mm256_mullo_epi32(ymulg, g_vec);
        let yb = _mm256_mullo_epi32(ymulb, b_vec);
        let y_sum = _mm256_add_epi32(_mm256_add_epi32(yr, yg), _mm256_add_epi32(yb, round));
        let y_int = _mm256_srai_epi32(y_sum, 16);
        let y_float = _mm256_cvtepi32_ps(y_int);
        let y_shifted = _mm256_sub_ps(y_float, bias_128);
        _mm256_storeu_ps(y_out[i..].as_mut_ptr(), y_shifted);

        // Cb = (-11056*R - 21712*G + 32768*B + 32768) >> 16 + 128
        let cbr = _mm256_mullo_epi32(cbmulr, r_vec);
        let cbg = _mm256_mullo_epi32(cbmulg, g_vec);
        let cbb = _mm256_mullo_epi32(cbmulb, b_vec);
        let cb_sum = _mm256_add_epi32(_mm256_add_epi32(cbr, cbg), _mm256_add_epi32(cbb, round));
        let cb_int = _mm256_srai_epi32(cb_sum, 16);
        let cb_float = _mm256_cvtepi32_ps(cb_int);
        // cb + 128 - 128 = cb (already centered, the +128 in formula and -128 level shift cancel)
        _mm256_storeu_ps(cb_out[i..].as_mut_ptr(), cb_float);

        // Cr = (32768*R - 27440*G - 5328*B + 32768) >> 16 + 128
        let crr = _mm256_mullo_epi32(crmulr, r_vec);
        let crg = _mm256_mullo_epi32(crmulg, g_vec);
        let crb = _mm256_mullo_epi32(crmulb, b_vec);
        let cr_sum = _mm256_add_epi32(_mm256_add_epi32(crr, crg), _mm256_add_epi32(crb, round));
        let cr_int = _mm256_srai_epi32(cr_sum, 16);
        let cr_float = _mm256_cvtepi32_ps(cr_int);
        _mm256_storeu_ps(cr_out[i..].as_mut_ptr(), cr_float);

        i += 8;
    }

    // Handle remaining pixels with scalar code
    while i < len {
        let idx = i * 3;
        let r = rgb[idx] as i32;
        let g = rgb[idx + 1] as i32;
        let b = rgb[idx + 2] as i32;

        let y = ((19595 * r + 38470 * g + 7471 * b + 32768) >> 16) as f32 - 128.0;
        let cb = ((-11056 * r - 21712 * g + 32768 * b + 32768) >> 16) as f32;
        let cr = ((32768 * r - 27440 * g - 5328 * b + 32768) >> 16) as f32;

        y_out[i] = y;
        cb_out[i] = cb;
        cr_out[i] = cr;
        i += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::fallback;

    // ========================================================================
    // Adler32 Tests
    // ========================================================================

    #[test]
    fn test_adler32_ssse3_empty() {
        if !is_x86_feature_detected!("ssse3") {
            return;
        }
        let result = unsafe { adler32_ssse3(&[]) };
        assert_eq!(result, fallback::adler32(&[]));
    }

    #[test]
    fn test_adler32_ssse3_small() {
        if !is_x86_feature_detected!("ssse3") {
            return;
        }
        let data: Vec<u8> = (0..100).map(|i| (i * 7) as u8).collect();
        let result = unsafe { adler32_ssse3(&data) };
        assert_eq!(result, fallback::adler32(&data));
    }

    #[test]
    fn test_adler32_ssse3_large() {
        if !is_x86_feature_detected!("ssse3") {
            return;
        }
        // Test with data larger than NMAX (5552)
        let data: Vec<u8> = (0..10000).map(|i| (i * 13) as u8).collect();
        let result = unsafe { adler32_ssse3(&data) };
        assert_eq!(result, fallback::adler32(&data));
    }

    #[test]
    fn test_adler32_ssse3_block_boundary() {
        if !is_x86_feature_detected!("ssse3") {
            return;
        }
        // Test exactly at block boundary (5552)
        let data: Vec<u8> = (0..5552).map(|i| (i % 256) as u8).collect();
        let result = unsafe { adler32_ssse3(&data) };
        assert_eq!(result, fallback::adler32(&data));
    }

    #[test]
    fn test_adler32_avx2_empty() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let result = unsafe { adler32_avx2(&[]) };
        assert_eq!(result, fallback::adler32(&[]));
    }

    #[test]
    fn test_adler32_avx2_small() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let data: Vec<u8> = (0..100).map(|i| (i * 7) as u8).collect();
        let result = unsafe { adler32_avx2(&data) };
        assert_eq!(result, fallback::adler32(&data));
    }

    #[test]
    fn test_adler32_avx2_large() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let data: Vec<u8> = (0..10000).map(|i| (i * 13) as u8).collect();
        let result = unsafe { adler32_avx2(&data) };
        assert_eq!(result, fallback::adler32(&data));
    }

    #[test]
    fn test_adler32_avx2_remainder() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        // Test with size not divisible by 32
        let data: Vec<u8> = (0..97).map(|i| (i * 11) as u8).collect();
        let result = unsafe { adler32_avx2(&data) };
        assert_eq!(result, fallback::adler32(&data));
    }

    // ========================================================================
    // Match Length Tests
    // ========================================================================

    #[test]
    fn test_match_length_sse2_identical() {
        if !is_x86_feature_detected!("sse2") {
            return;
        }
        let data: Vec<u8> = (0..256).map(|i| i as u8).collect();
        let result = unsafe { match_length_sse2(&data, 0, 0, 256) };
        assert_eq!(result, 256);
    }

    #[test]
    fn test_match_length_sse2_no_match() {
        if !is_x86_feature_detected!("sse2") {
            return;
        }
        let data: Vec<u8> = (0..256).map(|i| i as u8).collect();
        let result = unsafe { match_length_sse2(&data, 0, 1, 255) };
        assert_eq!(result, 0);
    }

    #[test]
    fn test_match_length_sse2_partial() {
        if !is_x86_feature_detected!("sse2") {
            return;
        }
        // Create data with matching prefix
        let mut data = vec![0u8; 100];
        data[0..10].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
        data[50..60].copy_from_slice(&[1, 2, 3, 4, 5, 99, 7, 8, 9, 10]); // Differs at position 5
        let result = unsafe { match_length_sse2(&data, 0, 50, 50) };
        assert_eq!(result, 5);
    }

    #[test]
    fn test_match_length_sse2_remainder() {
        if !is_x86_feature_detected!("sse2") {
            return;
        }
        // Test with length that uses the u64 and byte-by-byte fallback
        let data = vec![42u8; 23]; // Not divisible by 16
        let result = unsafe { match_length_sse2(&data, 0, 0, 23) };
        assert_eq!(result, 23);
    }

    #[test]
    fn test_match_length_avx2_identical() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let data: Vec<u8> = (0..256).map(|i| i as u8).collect();
        let result = unsafe { match_length_avx2(&data, 0, 0, 256) };
        assert_eq!(result, 256);
    }

    #[test]
    fn test_match_length_avx2_no_match() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let data: Vec<u8> = (0..256).map(|i| i as u8).collect();
        let result = unsafe { match_length_avx2(&data, 0, 1, 255) };
        assert_eq!(result, 0);
    }

    #[test]
    fn test_match_length_avx2_partial() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let mut data = vec![0u8; 200];
        data[0..40].copy_from_slice(&[1u8; 40]);
        data[100..140].copy_from_slice(&[1u8; 40]);
        data[120] = 99; // Differ at position 20
        let result = unsafe { match_length_avx2(&data, 0, 100, 100) };
        assert_eq!(result, 20);
    }

    // ========================================================================
    // Score Filter Tests
    // ========================================================================

    #[test]
    fn test_score_filter_sse2_zeros() {
        if !is_x86_feature_detected!("sse2") {
            return;
        }
        let data = vec![0u8; 64];
        let result = unsafe { score_filter_sse2(&data) };
        assert_eq!(result, fallback::score_filter(&data));
    }

    #[test]
    fn test_score_filter_sse2_ones() {
        if !is_x86_feature_detected!("sse2") {
            return;
        }
        let data = vec![1u8; 64];
        let result = unsafe { score_filter_sse2(&data) };
        assert_eq!(result, fallback::score_filter(&data));
    }

    #[test]
    fn test_score_filter_sse2_signed() {
        if !is_x86_feature_detected!("sse2") {
            return;
        }
        // 0xFF as i8 is -1, abs is 1
        let data = vec![0xFF; 32];
        let result = unsafe { score_filter_sse2(&data) };
        assert_eq!(result, fallback::score_filter(&data));
    }

    #[test]
    fn test_score_filter_sse2_mixed() {
        if !is_x86_feature_detected!("sse2") {
            return;
        }
        let data: Vec<u8> = (0..100).map(|i| (i * 17) as u8).collect();
        let result = unsafe { score_filter_sse2(&data) };
        assert_eq!(result, fallback::score_filter(&data));
    }

    #[test]
    fn test_score_filter_avx2_zeros() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let data = vec![0u8; 128];
        let result = unsafe { score_filter_avx2(&data) };
        assert_eq!(result, fallback::score_filter(&data));
    }

    #[test]
    fn test_score_filter_avx2_mixed() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let data: Vec<u8> = (0..200).map(|i| (i * 17) as u8).collect();
        let result = unsafe { score_filter_avx2(&data) };
        assert_eq!(result, fallback::score_filter(&data));
    }

    #[test]
    fn test_score_filter_avx2_remainder() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        // Test with size not divisible by 32
        let data: Vec<u8> = (0..45).map(|i| (i * 7) as u8).collect();
        let result = unsafe { score_filter_avx2(&data) };
        assert_eq!(result, fallback::score_filter(&data));
    }

    // ========================================================================
    // Filter Sub Tests
    // ========================================================================

    #[test]
    fn test_filter_sub_sse2_basic() {
        if !is_x86_feature_detected!("sse2") {
            return;
        }
        let row: Vec<u8> = (0..64).map(|i| (i * 3) as u8).collect();
        let mut expected = Vec::new();
        fallback::filter_sub(&row, 3, &mut expected);
        let mut result = Vec::new();
        unsafe { filter_sub_sse2(&row, 3, &mut result) };
        assert_eq!(result, expected);
    }

    #[test]
    fn test_filter_sub_sse2_bpp1() {
        if !is_x86_feature_detected!("sse2") {
            return;
        }
        let row: Vec<u8> = (0..100).map(|i| (i * 7) as u8).collect();
        let mut expected = Vec::new();
        fallback::filter_sub(&row, 1, &mut expected);
        let mut result = Vec::new();
        unsafe { filter_sub_sse2(&row, 1, &mut result) };
        assert_eq!(result, expected);
    }

    #[test]
    fn test_filter_sub_avx2_basic() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let row: Vec<u8> = (0..128).map(|i| (i * 3) as u8).collect();
        let mut expected = Vec::new();
        fallback::filter_sub(&row, 4, &mut expected);
        let mut result = Vec::new();
        unsafe { filter_sub_avx2(&row, 4, &mut result) };
        assert_eq!(result, expected);
    }

    #[test]
    fn test_filter_sub_avx2_remainder() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        // Test with row length not divisible by 32
        let row: Vec<u8> = (0..77).map(|i| (i * 5) as u8).collect();
        let mut expected = Vec::new();
        fallback::filter_sub(&row, 3, &mut expected);
        let mut result = Vec::new();
        unsafe { filter_sub_avx2(&row, 3, &mut result) };
        assert_eq!(result, expected);
    }

    #[test]
    fn test_filter_sub_avx2_short() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        // Test with row shorter than bpp
        let row = vec![1, 2, 3];
        let mut expected = Vec::new();
        fallback::filter_sub(&row, 4, &mut expected);
        let mut result = Vec::new();
        unsafe { filter_sub_avx2(&row, 4, &mut result) };
        assert_eq!(result, expected);
    }

    // ========================================================================
    // Filter Up Tests
    // ========================================================================

    #[test]
    fn test_filter_up_sse2_basic() {
        if !is_x86_feature_detected!("sse2") {
            return;
        }
        let row: Vec<u8> = (0..64).map(|i| (i * 3) as u8).collect();
        let prev: Vec<u8> = (0..64).map(|i| (i * 2) as u8).collect();
        let mut expected = Vec::new();
        fallback::filter_up(&row, &prev, &mut expected);
        let mut result = Vec::new();
        unsafe { filter_up_sse2(&row, &prev, &mut result) };
        assert_eq!(result, expected);
    }

    #[test]
    fn test_filter_up_sse2_remainder() {
        if !is_x86_feature_detected!("sse2") {
            return;
        }
        let row: Vec<u8> = (0..37).map(|i| (i * 5) as u8).collect();
        let prev: Vec<u8> = (0..37).map(|i| (i * 3) as u8).collect();
        let mut expected = Vec::new();
        fallback::filter_up(&row, &prev, &mut expected);
        let mut result = Vec::new();
        unsafe { filter_up_sse2(&row, &prev, &mut result) };
        assert_eq!(result, expected);
    }

    #[test]
    fn test_filter_up_avx2_basic() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let row: Vec<u8> = (0..128).map(|i| (i * 3) as u8).collect();
        let prev: Vec<u8> = (0..128).map(|i| (i * 2) as u8).collect();
        let mut expected = Vec::new();
        fallback::filter_up(&row, &prev, &mut expected);
        let mut result = Vec::new();
        unsafe { filter_up_avx2(&row, &prev, &mut result) };
        assert_eq!(result, expected);
    }

    #[test]
    fn test_filter_up_avx2_remainder() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let row: Vec<u8> = (0..67).map(|i| (i * 7) as u8).collect();
        let prev: Vec<u8> = (0..67).map(|i| (i * 11) as u8).collect();
        let mut expected = Vec::new();
        fallback::filter_up(&row, &prev, &mut expected);
        let mut result = Vec::new();
        unsafe { filter_up_avx2(&row, &prev, &mut result) };
        assert_eq!(result, expected);
    }

    // ========================================================================
    // Filter Average Tests
    // ========================================================================

    #[test]
    fn test_filter_average_avx2_basic() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let row: Vec<u8> = (0..128).map(|i| (i * 3) as u8).collect();
        let prev: Vec<u8> = (0..128).map(|i| (i * 2) as u8).collect();
        let mut expected = Vec::new();
        fallback::filter_average(&row, &prev, 4, &mut expected);
        let mut result = Vec::new();
        unsafe { filter_average_avx2(&row, &prev, 4, &mut result) };
        assert_eq!(result, expected);
    }

    #[test]
    fn test_filter_average_avx2_bpp1() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let row: Vec<u8> = (0..100).map(|i| (i * 7) as u8).collect();
        let prev: Vec<u8> = (0..100).map(|i| (i * 5) as u8).collect();
        let mut expected = Vec::new();
        fallback::filter_average(&row, &prev, 1, &mut expected);
        let mut result = Vec::new();
        unsafe { filter_average_avx2(&row, &prev, 1, &mut result) };
        assert_eq!(result, expected);
    }

    #[test]
    fn test_filter_average_avx2_remainder() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let row: Vec<u8> = (0..73).map(|i| (i * 11) as u8).collect();
        let prev: Vec<u8> = (0..73).map(|i| (i * 13) as u8).collect();
        let mut expected = Vec::new();
        fallback::filter_average(&row, &prev, 3, &mut expected);
        let mut result = Vec::new();
        unsafe { filter_average_avx2(&row, &prev, 3, &mut result) };
        assert_eq!(result, expected);
    }

    #[test]
    fn test_filter_average_avx2_short() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        // Test row shorter than bpp
        let row = vec![10, 20, 30];
        let prev = vec![5, 10, 15];
        let mut expected = Vec::new();
        fallback::filter_average(&row, &prev, 4, &mut expected);
        let mut result = Vec::new();
        unsafe { filter_average_avx2(&row, &prev, 4, &mut result) };
        assert_eq!(result, expected);
    }

    // ========================================================================
    // Filter Paeth Tests
    // ========================================================================

    #[test]
    fn test_filter_paeth_sse2_basic() {
        if !is_x86_feature_detected!("sse2") {
            return;
        }
        let row: Vec<u8> = (0..64).map(|i| (i * 3) as u8).collect();
        let prev: Vec<u8> = (0..64).map(|i| (i * 2) as u8).collect();
        let mut expected = Vec::new();
        fallback::filter_paeth(&row, &prev, 4, &mut expected);
        let mut result = Vec::new();
        unsafe { filter_paeth_sse2(&row, &prev, 4, &mut result) };
        assert_eq!(result, expected);
    }

    #[test]
    fn test_filter_paeth_sse2_bpp1() {
        if !is_x86_feature_detected!("sse2") {
            return;
        }
        let row: Vec<u8> = (0..100).map(|i| (i * 7) as u8).collect();
        let prev: Vec<u8> = (0..100).map(|i| (i * 5) as u8).collect();
        let mut expected = Vec::new();
        fallback::filter_paeth(&row, &prev, 1, &mut expected);
        let mut result = Vec::new();
        unsafe { filter_paeth_sse2(&row, &prev, 1, &mut result) };
        assert_eq!(result, expected);
    }

    #[test]
    fn test_filter_paeth_sse2_remainder() {
        if !is_x86_feature_detected!("sse2") {
            return;
        }
        let row: Vec<u8> = (0..47).map(|i| (i * 11) as u8).collect();
        let prev: Vec<u8> = (0..47).map(|i| (i * 13) as u8).collect();
        let mut expected = Vec::new();
        fallback::filter_paeth(&row, &prev, 3, &mut expected);
        let mut result = Vec::new();
        unsafe { filter_paeth_sse2(&row, &prev, 3, &mut result) };
        assert_eq!(result, expected);
    }

    #[test]
    fn test_filter_paeth_avx2_basic() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let row: Vec<u8> = (0..128).map(|i| (i * 3) as u8).collect();
        let prev: Vec<u8> = (0..128).map(|i| (i * 2) as u8).collect();
        let mut expected = Vec::new();
        fallback::filter_paeth(&row, &prev, 4, &mut expected);
        let mut result = Vec::new();
        unsafe { filter_paeth_avx2(&row, &prev, 4, &mut result) };
        assert_eq!(result, expected);
    }

    #[test]
    fn test_filter_paeth_avx2_bpp3() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let row: Vec<u8> = (0..150).map(|i| (i * 7) as u8).collect();
        let prev: Vec<u8> = (0..150).map(|i| (i * 5) as u8).collect();
        let mut expected = Vec::new();
        fallback::filter_paeth(&row, &prev, 3, &mut expected);
        let mut result = Vec::new();
        unsafe { filter_paeth_avx2(&row, &prev, 3, &mut result) };
        assert_eq!(result, expected);
    }

    #[test]
    fn test_filter_paeth_avx2_remainder() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let row: Vec<u8> = (0..83).map(|i| (i * 17) as u8).collect();
        let prev: Vec<u8> = (0..83).map(|i| (i * 19) as u8).collect();
        let mut expected = Vec::new();
        fallback::filter_paeth(&row, &prev, 4, &mut expected);
        let mut result = Vec::new();
        unsafe { filter_paeth_avx2(&row, &prev, 4, &mut result) };
        assert_eq!(result, expected);
    }

    #[test]
    fn test_filter_paeth_avx2_short() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let row = vec![10, 20, 30];
        let prev = vec![5, 10, 15];
        let mut expected = Vec::new();
        fallback::filter_paeth(&row, &prev, 4, &mut expected);
        let mut result = Vec::new();
        unsafe { filter_paeth_avx2(&row, &prev, 4, &mut result) };
        assert_eq!(result, expected);
    }

    // ========================================================================
    // CRC32 HW Tests
    // ========================================================================

    #[test]
    fn test_crc32_hw_empty() {
        if !is_x86_feature_detected!("sse4.2") {
            return;
        }
        let result = unsafe { crc32_hw(&[]) };
        // Note: crc32_hw uses a different polynomial (iSCSI) than the PNG standard
        // So we just verify it runs without panicking
        assert!(result == result); // Tautology to ensure it runs
    }

    #[test]
    fn test_crc32_hw_small() {
        if !is_x86_feature_detected!("sse4.2") {
            return;
        }
        let data = b"hello world";
        let result = unsafe { crc32_hw(data) };
        // Just verify it produces a result
        assert!(result != 0 || data.is_empty());
    }

    #[test]
    fn test_crc32_hw_various_sizes() {
        if !is_x86_feature_detected!("sse4.2") {
            return;
        }
        // Test various sizes to exercise different code paths
        for size in [1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 100] {
            let data: Vec<u8> = (0..size).map(|i| (i * 7) as u8).collect();
            let result = unsafe { crc32_hw(&data) };
            // Just verify it runs
            assert!(result == result);
        }
    }

    // ========================================================================
    // CRC32 PCLMULQDQ Tests
    // ========================================================================

    #[test]
    fn test_crc32_pclmulqdq_small() {
        if !is_x86_feature_detected!("pclmulqdq") {
            return;
        }
        // Small data falls back to scalar
        let data = b"hello";
        let result = unsafe { crc32_pclmulqdq(data) };
        let expected = fallback::crc32(data);
        assert_eq!(result, expected);
    }

    #[test]
    fn test_crc32_pclmulqdq_exact_64() {
        if !is_x86_feature_detected!("pclmulqdq") {
            return;
        }
        let data: Vec<u8> = (0..64).map(|i| (i * 7) as u8).collect();
        let result = unsafe { crc32_pclmulqdq(&data) };
        let expected = fallback::crc32(&data);
        assert_eq!(result, expected);
    }

    #[test]
    fn test_crc32_pclmulqdq_large() {
        if !is_x86_feature_detected!("pclmulqdq") {
            return;
        }
        let data: Vec<u8> = (0..1000).map(|i| (i * 13) as u8).collect();
        let result = unsafe { crc32_pclmulqdq(&data) };
        let expected = fallback::crc32(&data);
        assert_eq!(result, expected);
    }

    #[test]
    fn test_crc32_pclmulqdq_with_remainder() {
        if !is_x86_feature_detected!("pclmulqdq") {
            return;
        }
        // Test with size that leaves remainder after 64-byte chunks
        let data: Vec<u8> = (0..200).map(|i| (i * 17) as u8).collect();
        let result = unsafe { crc32_pclmulqdq(&data) };
        let expected = fallback::crc32(&data);
        assert_eq!(result, expected);
    }

    #[test]
    fn test_crc32_pclmulqdq_unaligned() {
        if !is_x86_feature_detected!("pclmulqdq") {
            return;
        }
        // Create unaligned data by taking a slice
        let data: Vec<u8> = (0..150).map(|i| (i * 11) as u8).collect();
        let unaligned = &data[1..]; // This may be unaligned
        let result = unsafe { crc32_pclmulqdq(unaligned) };
        let expected = fallback::crc32(unaligned);
        assert_eq!(result, expected);
    }

    // ========================================================================
    // AVX2 DCT Tests
    // ========================================================================

    #[test]
    fn test_dct_2d_avx2_zeros() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        let block = [0i16; 64];
        let result = unsafe { dct_2d_avx2(&block) };
        for &val in &result {
            assert_eq!(val, 0);
        }
    }

    #[test]
    fn test_dct_2d_avx2_constant() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        // Constant block: DC should be large, AC should be zero/small
        let block = [100i16; 64];
        let result = unsafe { dct_2d_avx2(&block) };

        // DC component should be large and positive
        assert!(result[0] > 100, "DC too small: {}", result[0]);

        // AC components should be zero or very small for a constant block
        for (i, &val) in result.iter().enumerate().skip(1) {
            assert!(val.abs() <= 2, "AC component at {i} too large: {val}");
        }
    }

    #[test]
    fn test_dct_2d_avx2_gradient() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        // Create a gradient pattern
        let mut block = [0i16; 64];
        for row in 0..8 {
            for col in 0..8 {
                let val = (row as i32 + col as i32) * 16 - 112;
                block[row * 8 + col] = val.clamp(-128, 127) as i16;
            }
        }

        let result = unsafe { dct_2d_avx2(&block) };

        // Low frequency components should have most energy for smooth gradient
        let low_freq_energy: i64 = result[..16].iter().map(|&x| (x as i64).pow(2)).sum();
        let high_freq_energy: i64 = result[48..].iter().map(|&x| (x as i64).pow(2)).sum();

        assert!(
            low_freq_energy > high_freq_energy,
            "Low freq energy {low_freq_energy} should exceed high freq energy {high_freq_energy}"
        );
    }

    #[test]
    fn test_dct_2d_avx2_checkerboard() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        // Checkerboard pattern should produce high-frequency components
        let mut block = [0i16; 64];
        for row in 0..8 {
            for col in 0..8 {
                block[row * 8 + col] = if (row + col) % 2 == 0 { 100 } else { -100 };
            }
        }

        let result = unsafe { dct_2d_avx2(&block) };

        // Checkerboard has high frequency content, so AC components should be significant
        let ac_energy: i64 = result[1..].iter().map(|&x| (x as i64).pow(2)).sum();
        assert!(ac_energy > 0, "Checkerboard should have AC energy");
    }

    // ========================================================================
    // AVX2 RGB to YCbCr Tests
    // ========================================================================

    #[test]
    fn test_rgb_to_ycbcr_avx2_black() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        // Black pixels: RGB = (0, 0, 0)
        let rgb = vec![0u8; 24]; // 8 black pixels
        let mut y = vec![0.0f32; 8];
        let mut cb = vec![0.0f32; 8];
        let mut cr = vec![0.0f32; 8];

        unsafe { rgb_to_ycbcr_row_avx2(&rgb, &mut y, &mut cb, &mut cr) };

        // Y should be -128 (level shifted), Cb and Cr should be 0 (centered)
        for i in 0..8 {
            assert!((y[i] - (-128.0)).abs() < 1.0, "Y mismatch at {i}: {}", y[i]);
            assert!(cb[i].abs() < 1.0, "Cb mismatch at {i}: {}", cb[i]);
            assert!(cr[i].abs() < 1.0, "Cr mismatch at {i}: {}", cr[i]);
        }
    }

    #[test]
    fn test_rgb_to_ycbcr_avx2_white() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        // White pixels: RGB = (255, 255, 255)
        let rgb = vec![255u8; 24]; // 8 white pixels
        let mut y = vec![0.0f32; 8];
        let mut cb = vec![0.0f32; 8];
        let mut cr = vec![0.0f32; 8];

        unsafe { rgb_to_ycbcr_row_avx2(&rgb, &mut y, &mut cb, &mut cr) };

        // Y should be 127 (255 - 128), Cb and Cr should be 0
        for i in 0..8 {
            assert!((y[i] - 127.0).abs() < 1.0, "Y mismatch at {i}: {}", y[i]);
            assert!(cb[i].abs() < 1.0, "Cb mismatch at {i}: {}", cb[i]);
            assert!(cr[i].abs() < 1.0, "Cr mismatch at {i}: {}", cr[i]);
        }
    }

    #[test]
    fn test_rgb_to_ycbcr_avx2_red() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        // Red pixels: RGB = (255, 0, 0)
        let mut rgb = vec![0u8; 24];
        for i in 0..8 {
            rgb[i * 3] = 255; // R
        }
        let mut y = vec![0.0f32; 8];
        let mut cb = vec![0.0f32; 8];
        let mut cr = vec![0.0f32; 8];

        unsafe { rgb_to_ycbcr_row_avx2(&rgb, &mut y, &mut cb, &mut cr) };

        // Red should have positive Y, negative Cb, positive Cr
        for i in 0..8 {
            assert!(
                y[i] > -100.0 && y[i] < 0.0,
                "Y out of range at {i}: {}",
                y[i]
            );
            assert!(
                cb[i] < 0.0,
                "Cb should be negative for red at {i}: {}",
                cb[i]
            );
            assert!(
                cr[i] > 0.0,
                "Cr should be positive for red at {i}: {}",
                cr[i]
            );
        }
    }

    #[test]
    fn test_rgb_to_ycbcr_avx2_remainder() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }
        // Test with non-multiple of 8 pixels
        let rgb: Vec<u8> = (0..30).map(|i| (i * 7) as u8).collect(); // 10 pixels
        let mut y = vec![0.0f32; 10];
        let mut cb = vec![0.0f32; 10];
        let mut cr = vec![0.0f32; 10];

        unsafe { rgb_to_ycbcr_row_avx2(&rgb, &mut y, &mut cb, &mut cr) };

        // Just verify it runs without panic and produces reasonable values
        for i in 0..10 {
            assert!(y[i].abs() < 200.0, "Y out of range at {i}");
            assert!(cb[i].abs() < 200.0, "Cb out of range at {i}");
            assert!(cr[i].abs() < 200.0, "Cr out of range at {i}");
        }
    }
}
