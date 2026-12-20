//! Discrete Cosine Transform (DCT) implementation for JPEG.
//!
//! The encoder uses a floating-point AAN transform. The public integer
//! variant uses a separable fixed-point butterfly with 13 fractional bits.

use std::f32::consts::{FRAC_1_SQRT_2, PI};

const CONST_BITS: i32 = 13;
const PASS1_BITS: i32 = 2;

/// Fixed-point constants for the DCT (scaled by 2^13)
/// These match libjpeg's jfdctint.c exactly
const FIX_0_298631336: i64 = 2446; // FIX(0.298631336)
const FIX_0_390180644: i64 = 3196; // FIX(0.390180644)
const FIX_0_541196100: i64 = 4433; // FIX(0.541196100)
const FIX_0_765366865: i64 = 6270; // FIX(0.765366865)
const FIX_0_899976223: i64 = 7373; // FIX(0.899976223)
const FIX_1_175875602: i64 = 9633; // FIX(1.175875602)
const FIX_1_501321110: i64 = 12299; // FIX(1.501321110)
const FIX_1_847759065: i64 = 15137; // FIX(1.847759065)
const FIX_1_961570560: i64 = 16069; // FIX(1.961570560)
const FIX_2_053119869: i64 = 16819; // FIX(2.053119869)
const FIX_2_562915447: i64 = 20995; // FIX(2.562915447)
const FIX_3_072711026: i64 = 25172; // FIX(3.072711026)

// Transpose of the inverse butterfly in decode/idct.rs. Retain all
// fractional bits until the end of each pass, including for AC terms.
// i64 keeps intermediate products in range for any public i16 input.
#[inline]
fn dct_pass([a, b, c, d, e, f, g, h]: [i64; 8], shift: i32) -> [i64; 8] {
    let (s0, s1, s2, s3) = (a + h, b + g, c + f, d + e);
    let (p, q, r, t) = (a - h, b - g, c - f, d - e);
    let (u, v) = (s0 - s3, s1 - s2);
    let rot = (u + v) * FIX_0_541196100;
    let common = (p + q + r + t) * FIX_1_175875602;
    let z1 = -(p + t) * FIX_0_899976223;
    let z2 = -(q + r) * FIX_2_562915447;
    let z3 = common - (q + t) * FIX_1_961570560;
    let z4 = common - (p + r) * FIX_0_390180644;
    [
        (s0 + s1 + s2 + s3) << CONST_BITS,
        p * FIX_1_501321110 + z1 + z4,
        rot + u * FIX_0_765366865,
        q * FIX_3_072711026 + z2 + z3,
        (s0 - s1 - s2 + s3) << CONST_BITS,
        r * FIX_2_053119869 + z2 + z4,
        rot - v * FIX_1_847759065,
        t * FIX_0_298631336 + z1 + z3,
    ]
    .map(|x| (x + (1 << (shift - 1))) >> shift)
}

/// Return normalized DCT coefficients for an 8×8 level-shifted sample block.
#[inline]
pub fn dct_2d_integer(block: &[i16; 64]) -> [i32; 64] {
    let mut columns = [[0; 8]; 8];
    for (y, row) in block.as_chunks::<8>().0.iter().enumerate() {
        let transformed = dct_pass(row.map(i64::from), CONST_BITS - PASS1_BITS);
        for x in 0..8 {
            columns[x][y] = transformed[x];
        }
    }
    let mut output = [0; 64];
    for (x, column) in columns.into_iter().enumerate() {
        for (y, v) in dct_pass(column, CONST_BITS + PASS1_BITS + 3)
            .into_iter()
            .enumerate()
        {
            output[8 * y + x] = v as i32;
        }
    }
    output
}

/// ARM64 entry point. Use the same arithmetic and rounding on all targets.
#[cfg(all(feature = "simd", target_arch = "aarch64"))]
pub fn dct_2d_integer_neon(block: &[i16; 64]) -> [i32; 64] {
    dct_2d_integer(block)
}

/// Select the best DCT implementation for the current platform.
/// Architecture-specific entry points share the fixed-point kernel.
///
/// Includes a fast path for constant blocks (common in flat image regions).
#[inline]
pub fn dct_2d_fast(block: &[i16; 64]) -> [i32; 64] {
    // Fast path: check if all values are the same (constant block)
    // This is common in flat image regions and provides ~2x speedup for those blocks
    let first = block[0];
    let is_constant = block[1..].iter().all(|&x| x == first);

    if is_constant {
        // For a constant block, only the DC coefficient is non-zero
        // DC = sum of all values = 64 * value, scaled by DCT normalization
        // After the two-pass DCT with PASS1_BITS scaling, DC = 8 * value
        let mut result = [0i32; 64];
        result[0] = (first as i32) * 8;
        return result;
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    {
        if is_x86_feature_detected!("avx2") {
            // Safety: we just checked for AVX2 support
            return unsafe { crate::simd::x86_64::dct_2d_avx2(block) };
        }
        dct_2d_integer(block)
    }

    #[cfg(all(feature = "simd", target_arch = "aarch64"))]
    {
        dct_2d_integer_neon(block)
    }

    #[cfg(not(all(feature = "simd", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        dct_2d_integer(block)
    }
}

pub fn quantize_block_integer(dct: &[i32; 64], quant_table: &[u16; 64]) -> [i16; 64] {
    let mut result = [0i16; 64];
    for i in 0..64 {
        // Round to nearest by adding half the divisor before dividing
        let q = quant_table[i] as i32;
        let coef = dct[i];
        if coef >= 0 {
            result[i] = ((coef + (q >> 1)) / q) as i16;
        } else {
            result[i] = ((coef - (q >> 1)) / q) as i16;
        }
    }
    result
}

// =============================================================================
// Floating-point DCT Implementation (original)
// =============================================================================

// AAN DCT constants - precomputed trigonometric values
// These are the scale factors for the AAN algorithm
const A1: f32 = FRAC_1_SQRT_2; // cos(4*pi/16) = 1/sqrt(2)
const A2: f32 = 0.541_196_1; // cos(6*pi/16) - cos(2*pi/16)
const A3: f32 = FRAC_1_SQRT_2; // cos(4*pi/16) = 1/sqrt(2)
const A4: f32 = 1.306_562_9; // cos(2*pi/16) + cos(6*pi/16)
const A5: f32 = 0.382_683_43; // cos(6*pi/16)

// Post-scaling factors for the AAN algorithm to produce correctly normalized DCT output
// These are: s[k] = 1/(4 * c[k]) where c[k] = cos(k*pi/16) for k > 0, c[0] = 1/sqrt(2)
const S: [f32; 8] = [
    0.353_553_4, // 1/(2*sqrt(2))
    0.254_897_8, // 1/(4*cos(pi/16))
    0.270_598_1, // 1/(4*cos(2*pi/16))
    0.300_672_4, // 1/(4*cos(3*pi/16))
    0.353_553_4, // 1/(4*cos(4*pi/16)) = 1/(2*sqrt(2))
    0.449_988_1, // 1/(4*cos(5*pi/16))
    0.653_281_5, // 1/(4*cos(6*pi/16))
    1.281_457_8, // 1/(4*cos(7*pi/16))
];

/// Perform 2D DCT on an 8x8 block using AAN fast DCT algorithm.
///
/// Uses the separable property: 2D DCT = 1D DCT on rows, then 1D DCT on columns.
/// Each 1D DCT uses the AAN algorithm with only 5 multiplications.
pub fn dct_2d(block: &[f32; 64]) -> [f32; 64] {
    let mut temp = [0.0f32; 64];
    let mut result = [0.0f32; 64];

    // 1D DCT on rows using AAN
    for row in 0..8 {
        let row_start = row * 8;
        let mut row_data = [0.0f32; 8];
        row_data.copy_from_slice(&block[row_start..row_start + 8]);
        aan_dct_1d(&mut row_data);
        temp[row_start..row_start + 8].copy_from_slice(&row_data);
    }

    // 1D DCT on columns using AAN
    for col in 0..8 {
        let mut col_data = [0.0f32; 8];

        for row in 0..8 {
            col_data[row] = temp[row * 8 + col];
        }

        aan_dct_1d(&mut col_data);

        for row in 0..8 {
            result[row * 8 + col] = col_data[row];
        }
    }

    result
}

/// Perform 1D DCT on 8 values using the AAN algorithm.
///
/// The AAN algorithm uses only 5 multiplications and 29 additions,
/// compared to 64 multiplications in the naive O(n²) approach.
/// Based on: Arai, Agui, and Nakajima, "A Fast DCT-SQ Scheme for Images", 1988.
#[inline]
fn aan_dct_1d(data: &mut [f32; 8]) {
    // Stage 1: Initial butterfly operations
    let tmp0 = data[0] + data[7];
    let tmp7 = data[0] - data[7];
    let tmp1 = data[1] + data[6];
    let tmp6 = data[1] - data[6];
    let tmp2 = data[2] + data[5];
    let tmp5 = data[2] - data[5];
    let tmp3 = data[3] + data[4];
    let tmp4 = data[3] - data[4];

    // Stage 2: Even part - process tmp0, tmp1, tmp2, tmp3
    let tmp10 = tmp0 + tmp3;
    let tmp13 = tmp0 - tmp3;
    let tmp11 = tmp1 + tmp2;
    let tmp12 = tmp1 - tmp2;

    data[0] = tmp10 + tmp11;
    data[4] = tmp10 - tmp11;

    // Rotation for indices 2 and 6
    let z1 = (tmp12 + tmp13) * A1; // A1 = cos(4*pi/16)
    data[2] = tmp13 + z1;
    data[6] = tmp13 - z1;

    // Stage 3: Odd part - process tmp4, tmp5, tmp6, tmp7
    let tmp10 = tmp4 + tmp5;
    let tmp11 = tmp5 + tmp6;
    let tmp12 = tmp6 + tmp7;

    // The rotator is modified from the standard AAN algorithm
    // to handle the odd part correctly
    let z5 = (tmp10 - tmp12) * A5; // A5 = cos(6*pi/16)
    let z2 = tmp10 * A2 + z5; // A2 = cos(6*pi/16) - cos(2*pi/16)
    let z4 = tmp12 * A4 + z5; // A4 = cos(2*pi/16) + cos(6*pi/16)
    let z3 = tmp11 * A3; // A3 = cos(4*pi/16)

    let z11 = tmp7 + z3;
    let z13 = tmp7 - z3;

    data[5] = z13 + z2;
    data[3] = z13 - z2;
    data[1] = z11 + z4;
    data[7] = z11 - z4;

    // Apply post-scaling to get properly normalized DCT coefficients
    for i in 0..8 {
        data[i] *= S[i];
    }
}

// Keep the old implementation for reference and for the IDCT
/// Precomputed cosine values for IDCT.
/// cos_table[i][j] = cos((2*i + 1) * j * PI / 16)
const COS_TABLE: [[f32; 8]; 8] = precompute_cos_table();

/// Precompute the cosine table at compile time.
const fn precompute_cos_table() -> [[f32; 8]; 8] {
    let mut table = [[0.0f32; 8]; 8];
    let mut i = 0;
    while i < 8 {
        let mut j = 0;
        while j < 8 {
            let angle = ((2 * i + 1) * j) as f32 * PI / 16.0;
            table[i][j] = cos_approx(angle);
            j += 1;
        }
        i += 1;
    }
    table
}

/// Approximate cosine for const fn (Taylor series).
const fn cos_approx(x: f32) -> f32 {
    let mut x = x;
    while x > PI {
        x -= 2.0 * PI;
    }
    while x < -PI {
        x += 2.0 * PI;
    }

    let x2 = x * x;
    let x4 = x2 * x2;
    let x6 = x4 * x2;
    let x8 = x4 * x4;

    1.0 - x2 / 2.0 + x4 / 24.0 - x6 / 720.0 + x8 / 40320.0
}

/// Normalization factors for IDCT.
/// alpha(0) = 1/sqrt(2), alpha(k) = 1 for k > 0
const ALPHA: [f32; 8] = [
    FRAC_1_SQRT_2, // 1/sqrt(2)
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
    1.0,
];

/// Perform inverse 2D DCT on an 8x8 block.
#[allow(dead_code)]
pub fn idct_2d(block: &[f32; 64]) -> [f32; 64] {
    let mut temp = [0.0f32; 64];
    let mut result = [0.0f32; 64];

    // 1D IDCT on columns
    for col in 0..8 {
        let mut col_in = [0.0f32; 8];
        let mut col_out = [0.0f32; 8];

        for row in 0..8 {
            col_in[row] = block[row * 8 + col];
        }

        idct_1d(&col_in, &mut col_out);

        for row in 0..8 {
            temp[row * 8 + col] = col_out[row];
        }
    }

    // 1D IDCT on rows
    for row in 0..8 {
        let row_start = row * 8;
        idct_1d(
            &temp[row_start..row_start + 8],
            &mut result[row_start..row_start + 8],
        );
    }

    result
}

fn idct_1d(input: &[f32], output: &mut [f32]) {
    debug_assert_eq!(input.len(), 8);
    debug_assert_eq!(output.len(), 8);

    for n in 0..8 {
        let mut sum = 0.0f32;
        for k in 0..8 {
            sum += ALPHA[k] * input[k] * COS_TABLE[n][k];
        }
        output[n] = 0.5 * sum;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dct_dc_component() {
        // All zeros should give all zeros
        let block = [0.0f32; 64];
        let result = dct_2d(&block);
        for &val in &result {
            assert!((val).abs() < 0.001);
        }
    }

    #[test]
    fn test_dct_constant_block() {
        // Constant block: DC component should be non-zero, AC should be small
        let block = [100.0f32; 64];
        let result = dct_2d(&block);

        // DC component (index 0) should be large
        assert!(result[0].abs() > 100.0);

        // AC components should be relatively small compared to DC
        // (some numerical error is expected with the const fn cos approximation)
        for &val in result.iter().skip(1) {
            assert!(val.abs() < 5.0, "AC component too large: {val}");
        }
    }

    #[test]
    fn test_dct_idct_roundtrip() {
        let mut block = [0.0f32; 64];
        for (i, item) in block.iter_mut().enumerate() {
            *item = (i as f32 * 4.0) - 128.0;
        }

        let dct = dct_2d(&block);
        let recovered = idct_2d(&dct);

        // Allow some numerical error due to const fn cos approximation
        for i in 0..64 {
            assert!(
                (block[i] - recovered[i]).abs() < 5.0,
                "Mismatch at {}: {} vs {}",
                i,
                block[i],
                recovered[i]
            );
        }
    }

    #[test]
    fn test_cos_table_values() {
        // cos(0) = 1
        assert!((COS_TABLE[0][0] - 1.0).abs() < 0.0001);

        // cos(pi/4) = 1/sqrt(2) ≈ 0.707
        // This is cos((2*0 + 1) * 2 * PI / 16) = cos(PI/8)
        assert!((COS_TABLE[0][2] - (PI / 8.0).cos()).abs() < 0.001);
    }

    // ==========================================================================
    // Integer DCT Tests
    // ==========================================================================

    #[test]
    fn test_integer_dct_zeros() {
        // All zeros should give all zeros
        let block = [0i16; 64];
        let result = dct_2d_integer(&block);
        for &val in &result {
            assert_eq!(val, 0);
        }
    }

    #[test]
    fn test_integer_dct_constant_block() {
        // Constant block (level-shifted): DC should be large, AC should be zero/small
        let block = [100i16; 64]; // Represents 228 in original (100 + 128)
        let result = dct_2d_integer(&block);

        // DC component should be large and positive
        assert!(result[0] > 100, "DC too small: {}", result[0]);

        // AC components should be zero or very small for a constant block
        for (i, &val) in result.iter().enumerate().skip(1) {
            assert!(val.abs() <= 1, "AC component at {i} too large: {val}");
        }
    }

    #[test]
    fn test_integer_dct_energy_preservation() {
        // Test that integer DCT preserves energy reasonably
        // (The integer and float DCT use different algorithms with different scaling,
        // so we test properties rather than exact values)
        let mut block = [0i16; 64];

        // Create a gradient pattern - values in range -128..127
        for row in 0..8 {
            for col in 0..8 {
                let val = (row as i32 + col as i32) * 16 - 112;
                block[row * 8 + col] = val.clamp(-128, 127) as i16;
            }
        }

        let result = dct_2d_integer(&block);

        // DC coefficient should capture the average
        // For our gradient, average is around 0, so DC should be small
        assert!(
            result[0].abs() < 50,
            "DC coefficient unexpectedly large: {}",
            result[0]
        );

        // Low frequency AC coefficients should have most of the energy
        // for a smooth gradient
        let low_freq_energy: i64 = result[..16].iter().map(|&x| (x as i64).pow(2)).sum();
        let high_freq_energy: i64 = result[48..].iter().map(|&x| (x as i64).pow(2)).sum();

        assert!(
            low_freq_energy > high_freq_energy,
            "Low freq energy {low_freq_energy} should exceed high freq energy {high_freq_energy}"
        );
    }

    #[test]
    fn test_integer_quantize() {
        let mut block = [0i16; 64];
        block[0] = 100; // Level-shifted pixel value

        let dct = dct_2d_integer(&block);

        // Create a simple quantization table
        let mut quant = [16u16; 64];
        quant[0] = 16; // DC quantizer

        let quantized = quantize_block_integer(&dct, &quant);

        // DC should be quantized to a non-zero value
        assert!(quantized[0] != 0, "DC was quantized to zero");
    }

    // ==========================================================================
    // Extended DCT Tests for Coverage
    // ==========================================================================

    #[test]
    fn test_dct_2d_fast_matches_integer() {
        let mut block = [0i16; 64];
        for i in 0..64 {
            block[i] = ((i as i32 * 7) % 256 - 128) as i16;
        }

        let fast_result = dct_2d_fast(&block);
        let int_result = dct_2d_integer(&block);

        assert_eq!(fast_result, int_result);
    }

    #[test]
    fn test_dct_2d_fast_constant_block_shortcut() {
        // Test that the constant block shortcut in dct_2d_fast works correctly
        // When all pixels are the same value, only DC should be non-zero

        // Test with value 0
        let block_zero = [0i16; 64];
        let result = dct_2d_fast(&block_zero);
        assert_eq!(result[0], 0, "DC should be 0 for zero block");
        for (i, &val) in result.iter().enumerate().skip(1) {
            assert_eq!(val, 0, "AC component at {i} should be 0 for constant block");
        }

        // Test with positive constant value
        let block_pos = [50i16; 64];
        let result = dct_2d_fast(&block_pos);
        assert_eq!(
            result[0],
            50 * 8,
            "DC should be value * 8 for constant block"
        );
        for (i, &val) in result.iter().enumerate().skip(1) {
            assert_eq!(val, 0, "AC component at {i} should be 0 for constant block");
        }

        // Test with negative constant value
        let block_neg = [-30i16; 64];
        let result = dct_2d_fast(&block_neg);
        assert_eq!(
            result[0],
            -30 * 8,
            "DC should be value * 8 for negative constant"
        );
        for (i, &val) in result.iter().enumerate().skip(1) {
            assert_eq!(val, 0, "AC component at {i} should be 0 for constant block");
        }

        // Test with max value
        let block_max = [127i16; 64];
        let result = dct_2d_fast(&block_max);
        assert_eq!(
            result[0],
            127 * 8,
            "DC should be value * 8 for max constant"
        );

        // Test with min value
        let block_min = [-128i16; 64];
        let result = dct_2d_fast(&block_min);
        assert_eq!(
            result[0],
            -128 * 8,
            "DC should be value * 8 for min constant"
        );
    }

    #[test]
    fn test_dct_2d_fast_non_constant_block() {
        // Test that non-constant blocks don't take the shortcut
        // Use a gradient pattern that will produce significant AC components
        let mut block = [0i16; 64];
        for i in 0..64 {
            block[i] = (i as i16) - 32; // Range from -32 to 31
        }

        let result = dct_2d_fast(&block);

        // DC should be non-zero for this pattern
        // The sum of -32 to 31 is (-32 + 31) * 32 = -32, so DC should be small but present

        // AC components should be non-zero for a gradient
        let non_zero_ac = result.iter().skip(1).filter(|&&v| v != 0).count();
        assert!(
            non_zero_ac > 0,
            "Gradient block should have non-zero AC components"
        );
    }

    #[test]
    fn test_quantize_block_integer_negative_values() {
        // Test quantization with negative DCT coefficients
        let mut dct = [0i32; 64];
        dct[0] = 100;
        dct[1] = -50;
        dct[2] = 75;
        dct[3] = -25;

        let quant = [16u16; 64];
        let quantized = quantize_block_integer(&dct, &quant);

        // Positive: (100 + 8) / 16 = 6
        assert_eq!(quantized[0], 6);
        // Negative: (-50 - 8) / 16 = -3
        assert_eq!(quantized[1], -3);
        // Positive: (75 + 8) / 16 = 5
        assert_eq!(quantized[2], 5);
        // Negative: (-25 - 8) / 16 = -2
        assert_eq!(quantized[3], -2);
    }

    #[test]
    fn test_quantize_block_integer_various_quant_tables() {
        let dct = [100i32; 64];

        // Test with different quantization values
        let quant_low = [8u16; 64];
        let quant_high = [64u16; 64];

        let q_low = quantize_block_integer(&dct, &quant_low);
        let q_high = quantize_block_integer(&dct, &quant_high);

        // Lower quantizer = larger quantized value
        assert!(q_low[0] > q_high[0]);
        assert_eq!(q_low[0], (100 + 4) / 8); // 13
        assert_eq!(q_high[0], (100 + 32) / 64); // 2
    }

    #[test]
    fn test_quantize_block_integer_edge_values() {
        let mut dct = [0i32; 64];
        // Test with values that round exactly
        dct[0] = 16; // Should round to 1 with quant=16
        dct[1] = 8; // Edge case: exactly half
        dct[2] = 7; // Just under half

        let quant = [16u16; 64];
        let quantized = quantize_block_integer(&dct, &quant);

        // (16 + 8) / 16 = 1
        assert_eq!(quantized[0], 1);
        // (8 + 8) / 16 = 1
        assert_eq!(quantized[1], 1);
        // (7 + 8) / 16 = 0
        assert_eq!(quantized[2], 0);
    }

    #[test]
    fn test_integer_dct_checkerboard() {
        // Checkerboard pattern should produce high-frequency components
        let mut block = [0i16; 64];
        for row in 0..8 {
            for col in 0..8 {
                block[row * 8 + col] = if (row + col) % 2 == 0 { 100 } else { -100 };
            }
        }

        let result = dct_2d_integer(&block);

        // Checkerboard has high frequency content, so AC components should be significant
        // The (7,7) frequency component should be largest for perfect checkerboard
        let ac_energy: i64 = result[1..].iter().map(|&x| (x as i64).pow(2)).sum();
        assert!(ac_energy > 0, "Checkerboard should have AC energy");
    }

    #[test]
    fn test_integer_dct_horizontal_stripes() {
        // Horizontal stripes pattern
        let mut block = [0i16; 64];
        for row in 0..8 {
            let val = if row % 2 == 0 { 100i16 } else { -100 };
            for col in 0..8 {
                block[row * 8 + col] = val;
            }
        }

        let result = dct_2d_integer(&block);

        // DC should be near zero (equal amounts of +100 and -100)
        assert!(result[0].abs() < 10, "DC should be small: {}", result[0]);
    }

    #[test]
    fn test_integer_dct_vertical_stripes() {
        // Vertical stripes pattern
        let mut block = [0i16; 64];
        for row in 0..8 {
            for col in 0..8 {
                block[row * 8 + col] = if col % 2 == 0 { 100 } else { -100 };
            }
        }

        let result = dct_2d_integer(&block);

        // DC should be near zero
        assert!(result[0].abs() < 10, "DC should be small: {}", result[0]);
    }

    #[test]
    fn test_integer_dct_extreme_values() {
        // Test with maximum positive values
        let block_max = [127i16; 64];
        let result_max = dct_2d_integer(&block_max);
        assert!(
            result_max[0] > 0,
            "DC should be positive for positive block"
        );

        // Test with maximum negative values
        let block_min = [-128i16; 64];
        let result_min = dct_2d_integer(&block_min);
        assert!(
            result_min[0] < 0,
            "DC should be negative for negative block"
        );
    }

    #[test]
    fn test_float_dct_gradient() {
        // Test float DCT with a gradient
        let mut block = [0.0f32; 64];
        for row in 0..8 {
            for col in 0..8 {
                block[row * 8 + col] = (row + col) as f32 * 10.0;
            }
        }

        let result = dct_2d(&block);

        // DC should capture the average (sum / 64)
        let _avg: f32 = block.iter().sum::<f32>() / 64.0;
        // DC coefficient is scaled, so just verify it's proportional
        assert!(result[0] > 0.0, "DC should be positive");
    }

    #[test]
    fn test_float_dct_single_pixel() {
        // Only one non-zero pixel
        let mut block = [0.0f32; 64];
        block[0] = 100.0;

        let result = dct_2d(&block);

        // Should have energy spread across frequencies
        let total_energy: f32 = result.iter().map(|&x| x * x).sum();
        assert!(total_energy > 0.0, "Should have energy");
    }

    #[test]
    fn test_idct_2d_dc_only() {
        // IDCT of a block with only DC coefficient
        let mut block = [0.0f32; 64];
        block[0] = 100.0;

        let result = idct_2d(&block);

        // All pixels should be approximately equal (DC spreads evenly)
        let avg = result.iter().sum::<f32>() / 64.0;
        for &val in &result {
            assert!(
                (val - avg).abs() < 1.0,
                "DC-only IDCT should produce uniform values"
            );
        }
    }

    #[test]
    fn test_cos_table_symmetry() {
        // Verify cos table has expected symmetry properties
        for i in 0..8 {
            // cos(0) for any row should be 1
            assert!(
                (COS_TABLE[i][0] - 1.0).abs() < 0.01,
                "COS_TABLE[{i}][0] should be ~1.0"
            );
        }
    }

    #[test]
    fn test_alpha_values() {
        // First element should be 1/sqrt(2)
        assert!((ALPHA[0] - FRAC_1_SQRT_2).abs() < 0.0001);
        // All other elements should be 1.0
        for &a in &ALPHA[1..] {
            assert!((a - 1.0).abs() < 0.0001);
        }
    }

    #[test]
    fn test_aan_scale_factors() {
        // Verify S array has positive values
        for &s in &S {
            assert!(s > 0.0, "Scale factor should be positive");
            assert!(s < 2.0, "Scale factor should be less than 2");
        }
    }

    #[test]
    fn dct_matches_cosine_basis() {
        for k in 0..64 {
            let mut block = [0i16; 64];
            block[k] = 127;
            let actual = dct_2d_fast(&block);
            let float = dct_2d(&block.map(f32::from));
            let basis = |n: usize, f: usize| {
                if f == 0 {
                    FRAC_1_SQRT_2
                } else {
                    (((2 * n + 1) * f) as f32 * PI / 16.).cos()
                }
            };
            for i in 0..64 {
                let expected = 127.0 * 0.25 * basis(k % 8, i % 8) * basis(k / 8, i / 8);
                assert!((actual[i] as f32 - expected).abs() < 1.0);
                assert!((float[i] - expected).abs() < 0.001);
            }
        }
    }
}
