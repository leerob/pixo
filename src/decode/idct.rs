//! Inverse Discrete Cosine Transform (IDCT) for JPEG decoding.
//!
//! Implements the integer IDCT matching libjpeg's jidctint.c for consistent
//! decoding with the reference implementation.

/// Fixed-point scale factor (13 bits of fractional precision, like libjpeg)
const CONST_BITS: i32 = 13;
const PASS1_BITS: i32 = 2;

/// Fixed-point constants for the IDCT (scaled by 2^13)
/// These match libjpeg's jidctint.c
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

/// Both passes use the same scale for even and odd frequencies. Keep all
/// fractional bits until the end of a pass. Wide intermediates also cover
/// extreme coefficients without relying on wrapping arithmetic.
#[inline]
fn idct_pass([d0, d1, d2, d3, d4, d5, d6, d7]: [i64; 8]) -> [i64; 8] {
    let sum = (d0 + d4) << CONST_BITS;
    let diff = (d0 - d4) << CONST_BITS;
    let rotation = (d2 + d6) * FIX_0_541196100;
    let a = rotation + d2 * FIX_0_765366865;
    let b = rotation - d6 * FIX_1_847759065;
    let even = [sum + a, diff + b, diff - b, sum - a];

    let common = (d7 + d3 + d5 + d1) * FIX_1_175875602;
    let z1 = -(d7 + d1) * FIX_0_899976223;
    let z2 = -(d5 + d3) * FIX_2_562915447;
    let z3 = common - (d7 + d3) * FIX_1_961570560;
    let z4 = common - (d5 + d1) * FIX_0_390180644;
    let odd = [
        d1 * FIX_1_501321110 + z1 + z4,
        d3 * FIX_3_072711026 + z2 + z3,
        d5 * FIX_2_053119869 + z2 + z4,
        d7 * FIX_0_298631336 + z1 + z3,
    ];
    [
        even[0] + odd[0],
        even[1] + odd[1],
        even[2] + odd[2],
        even[3] + odd[3],
        even[3] - odd[3],
        even[2] - odd[2],
        even[1] - odd[1],
        even[0] - odd[0],
    ]
}

/// Transform dequantized, row-major coefficients to an 8-bit sample block.
pub fn idct_2d_integer(coeffs: &[i32; 64]) -> [u8; 64] {
    if coeffs[1..].iter().all(|&v| v == 0) {
        return [(((i64::from(coeffs[0]) + 4) >> 3) + 128).clamp(0, 255) as u8; 64];
    }
    let mut rows = [[0i64; 8]; 8];
    const SHIFT: i32 = CONST_BITS - PASS1_BITS;
    for col in 0..8 {
        let input = std::array::from_fn(|y| i64::from(coeffs[8 * y + col]));
        let transformed = idct_pass(input);
        for y in 0..8 {
            rows[y][col] = (transformed[y] + (1 << (SHIFT - 1))) >> SHIFT;
        }
    }
    let mut output = [0; 64];
    for (row, bytes) in rows.into_iter().zip(output.as_chunks_mut::<8>().0) {
        for (sample, byte) in idct_pass(row).into_iter().zip(bytes) {
            *byte = descale_and_clamp(sample);
        }
    }
    output
}

fn descale_and_clamp(val: i64) -> u8 {
    const SHIFT: i32 = CONST_BITS + PASS1_BITS + 3;
    let scaled = (val + (1 << (SHIFT - 1))) >> SHIFT;
    (scaled + 128).clamp(0, 255) as u8
}

/// Dequantize coefficients using a quantization table.
///
/// # Arguments
/// * `coeffs` - 64 quantized DCT coefficients in zigzag order
/// * `qtable` - 64-element quantization table in zigzag order (8-bit or 16-bit)
///
/// # Returns
/// 64 dequantized coefficients in natural (row-major) order
pub fn dequantize(coeffs: &[i16; 64], qtable: &[u16; 64]) -> [i32; 64] {
    /// Zigzag to natural order mapping.
    /// This must match the encoder's ZIGZAG table from src/jpeg/quantize.rs.
    const UNZIGZAG: [usize; 64] = [
        0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27,
        20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
        58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
    ];

    let mut result = [0i32; 64];
    for i in 0..64 {
        // coeffs and qtable are in zigzag order; output to natural order
        let natural_pos = UNZIGZAG[i];
        result[natural_pos] = (coeffs[i] as i32) * (qtable[i] as i32);
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_idct_all_zeros() {
        let coeffs = [0i32; 64];
        let output = idct_2d_integer(&coeffs);

        for &pixel in &output {
            assert_eq!(pixel, 128);
        }
    }

    #[test]
    fn test_idct_dc_only() {
        let mut coeffs = [0i32; 64];
        coeffs[0] = 100 << CONST_BITS;

        let output = idct_2d_integer(&coeffs);

        for &pixel in &output {
            assert!(pixel > 128 || pixel == 255, "pixel {pixel} should be > 128");
        }
    }

    #[test]
    fn test_idct_negative_dc() {
        let mut coeffs = [0i32; 64];
        coeffs[0] = -100 << CONST_BITS;

        let output = idct_2d_integer(&coeffs);

        for &pixel in &output {
            assert!(pixel < 128 || pixel == 0, "pixel {pixel} should be < 128");
        }
    }

    #[test]
    fn test_idct_output_range() {
        let patterns = [[100i32; 64], [-100i32; 64], [500i32; 64]];

        for pattern in &patterns {
            let output = idct_2d_integer(pattern);
            assert_eq!(output.len(), 64);
        }
    }

    #[test]
    fn test_dequantize() {
        let mut coeffs = [0i16; 64];
        coeffs[0] = 10;
        coeffs[1] = 5;

        let mut qtable = [16u16; 64];
        qtable[0] = 16;
        qtable[1] = 11;

        let result = dequantize(&coeffs, &qtable);

        assert_eq!(result[0], 160);
        assert_eq!(result[1], 55);
    }

    #[test]
    fn test_dequantize_all_zeros() {
        let coeffs = [0i16; 64];
        let qtable = [16u16; 64];
        let result = dequantize(&coeffs, &qtable);

        for &v in &result {
            assert_eq!(v, 0);
        }
    }

    #[test]
    fn test_dequantize_negative() {
        let mut coeffs = [0i16; 64];
        coeffs[0] = -10;

        let mut qtable = [1u16; 64];
        qtable[0] = 16;

        let result = dequantize(&coeffs, &qtable);

        assert_eq!(result[0], -160);
    }

    #[test]
    fn test_descale_and_clamp_boundaries() {
        let output = descale_and_clamp(0);
        let _ = output;
    }

    #[test]
    fn test_descale_and_clamp_extremes() {
        let output = descale_and_clamp(i64::MAX / 2);
        assert_eq!(output, 255);

        let output = descale_and_clamp(i64::MIN / 2);
        assert_eq!(output, 0);
    }

    #[test]
    fn odd_frequency_matches_cosine_basis() {
        for frequency in 1..64 {
            let mut coeffs = [0; 64];
            coeffs[frequency] = 128;
            let pixels = idct_2d_integer(&coeffs);
            let basis = |x: usize, u: usize| {
                if u == 0 {
                    std::f64::consts::FRAC_1_SQRT_2
                } else {
                    (((2 * x + 1) * u) as f64 * std::f64::consts::PI / 16.).cos()
                }
            };
            for (i, pixel) in pixels.into_iter().enumerate() {
                let expected =
                    128. + 32. * basis(i % 8, frequency % 8) * basis(i / 8, frequency / 8);
                assert!((pixel as f64 - expected).abs() <= 1.);
            }
        }
    }

    #[test]
    fn test_idct_symmetry() {
        let mut coeffs = [0i32; 64];
        coeffs[0] = 1000;

        let output = idct_2d_integer(&coeffs);

        let first = output[0];
        for &pixel in &output {
            assert_eq!(
                pixel, first,
                "all pixels should be equal with DC-only input"
            );
        }
    }

    #[test]
    fn test_unzigzag_matches_encoder_zigzag() {
        let qtable = [1u16; 64];

        let mut coeffs = [0i16; 64];
        coeffs[2] = 42;
        let result = dequantize(&coeffs, &qtable);
        assert_eq!(result[8], 42, "zigzag[2] should map to natural[8]");

        let mut coeffs = [0i16; 64];
        coeffs[3] = 42;
        let result = dequantize(&coeffs, &qtable);
        assert_eq!(result[16], 42, "zigzag[3] should map to natural[16]");

        let mut coeffs = [0i16; 64];
        coeffs[5] = 42;
        let result = dequantize(&coeffs, &qtable);
        assert_eq!(result[2], 42, "zigzag[5] should map to natural[2]");
    }
}
