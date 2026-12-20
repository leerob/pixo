//! Pixel correctness, resource limits and public API invariants.
use pixo::{
    compress::lz77::{CostModel, LongestMatchCache, Lz77Compressor},
    jpeg::{self, JpegOptions, Subsampling},
    png::{self, PngOptions, QuantizationMode},
    resize, ColorType, ResizeAlgorithm, ResizeOptions,
};

#[test]
fn optimized_and_progressive_jpegs_preserve_the_same_pixels() {
    for (color, sampling) in [
        (ColorType::Gray, Subsampling::S444),
        (ColorType::Rgb, Subsampling::S444),
        (ColorType::Rgb, Subsampling::S420),
    ] {
        let pixels: Vec<_> = (0..37 * 25 * color.bytes_per_pixel())
            .map(|i| (i * 47 + i / 13) as u8)
            .collect();
        for trellis in [false, true] {
            let mut opts = JpegOptions::builder(37, 25)
                .color_type(color)
                .quality(85)
                .subsampling(sampling)
                .trellis_quant(trellis)
                .build();
            let reference = image::load_from_memory(&jpeg::encode(&pixels, &opts).unwrap())
                .unwrap()
                .into_rgb8();
            for progressive in [false, true] {
                for optimized in [false, true] {
                    opts.progressive = progressive;
                    opts.optimize_huffman = optimized;
                    opts.restart_interval = Some(3);
                    let bytes = jpeg::encode(&pixels, &opts).unwrap();
                    let decoded = image::load_from_memory(&bytes).unwrap().into_rgb8();
                    assert!(decoded == reference,
                        "{color:?} {sampling:?} progressive={progressive} optimized={optimized} trellis={trellis}");
                }
            }
        }
    }
}

#[test]
fn grayscale_reduction_round_trips_dark_and_packed_samples() {
    for samples in [
        [0, 1, 2, 3, 15],
        [0, 255, 255, 0, 255],
        [0, 85, 170, 255, 85],
        [17, 34, 51, 68, 85],
    ] {
        let rgb: Vec<_> = samples.iter().flat_map(|&v| [v; 3]).collect();
        let opts = PngOptions::builder(5, 1)
            .color_type(ColorType::Rgb)
            .reduce_color_type(true)
            .build();
        let bytes = png::encode(&rgb, &opts).unwrap();
        assert_eq!(
            image::load_from_memory(&bytes)
                .unwrap()
                .into_luma8()
                .as_raw(),
            &samples
        );
    }
}

#[test]
fn lossless_presets_preserve_hidden_colors() {
    let pixels: Vec<u8> = (0..300)
        .flat_map(|i| [i as u8, (i / 256) as u8, 49, 0])
        .collect();
    for preset in 0..=2 {
        let opts = PngOptions::from_preset(30, 10, preset);
        let bytes = png::encode(&pixels, &opts).unwrap();
        assert_eq!(
            image::load_from_memory(&bytes)
                .unwrap()
                .into_rgba8()
                .as_raw(),
            &pixels
        );
    }
}

#[test]
fn indexed_input_and_quantization_reject_invalid_values() {
    let palette = [[1, 2, 3]];
    assert!(png::encode_indexed(&[1], 1, 1, &palette, None).is_err());
    assert!(png::encode_indexed(&[], 0, 1, &palette, None).is_err());
    let opts = PngOptions::builder(1, 1)
        .quantization_mode(QuantizationMode::Force)
        .quantization_max_colors(0)
        .build();
    assert!(png::encode(&[0; 4], &opts).is_err());
}

#[test]
fn resize_guards_intermediate_dimensions_and_centers_singletons() {
    let opts = ResizeOptions::builder(1, 65536)
        .dst(65536, 1)
        .color_type(ColorType::Gray)
        .algorithm(ResizeAlgorithm::Lanczos3)
        .build();
    assert!(resize::resize(&vec![0; 65536], &opts).is_err());
    let opts = ResizeOptions::builder(2, 2)
        .dst(1, 1)
        .color_type(ColorType::Gray)
        .algorithm(ResizeAlgorithm::Bilinear)
        .build();
    assert_eq!(resize::resize(&[0, 20, 40, 60], &opts).unwrap(), [30]);
}

#[test]
fn cached_parse_matches_uncached_even_when_input_changes() {
    let mut cache = LongestMatchCache::new(0);
    let mut compressor = Lz77Compressor::new(9);
    let costs = CostModel::fixed();
    for seed in [1, 3, 8, 8, 37, 255] {
        let data: Vec<_> = (0..1024).map(|i| ((i * i + 37 * i) % seed) as u8).collect();
        let expected = compressor.compress_optimal(&data, &costs);
        assert_eq!(
            compressor.compress_optimal_cached(&data, &costs, &mut cache),
            expected
        );
    }
}

#[cfg(feature = "simd")]
#[test]
fn simd_uses_only_available_bytes() {
    assert_eq!(pixo::simd::match_length(&[42; 32], 1, 30, usize::MAX), 2);
    assert_eq!(pixo::simd::match_length(&[], usize::MAX, 0, 64), 0);
    assert!(
        std::panic::catch_unwind(|| pixo::simd::filter_up(&[0; 32], &[0], &mut vec![])).is_err()
    );
}

#[cfg(feature = "cli")]
mod decoding {
    use super::*;
    use pixo::decode::{decode_jpeg, decode_png};

    #[test]
    fn decoded_benchmark_pngs_match_independent_decoder() {
        for name in ["rocket", "avatar-color", "playground"] {
            let bytes = std::fs::read(format!("tests/fixtures/{name}.png")).unwrap();
            let reference = image::load_from_memory(&bytes).unwrap();
            let decoded = decode_png(&bytes).unwrap();
            assert_eq!(
                (decoded.width, decoded.height),
                (reference.width(), reference.height())
            );
            assert!(reference.as_bytes() == decoded.pixels, "{name}");
        }
    }

    #[test]
    fn restart_intervals_and_partial_blocks_match_reference() {
        let pixels: Vec<_> = (0..41 * 23).map(|i| (i * 31 + i / 9) as u8).collect();
        for interval in [None, Some(1), Some(3)] {
            let opts = JpegOptions::builder(41, 23)
                .color_type(ColorType::Gray)
                .quality(93)
                .optimize_huffman(true)
                .restart_interval(interval)
                .build();
            let bytes = jpeg::encode(&pixels, &opts).unwrap();
            let reference = image::load_from_memory(&bytes).unwrap().into_luma8();
            let decoded = decode_jpeg(&bytes).unwrap();
            assert!(decoded
                .pixels
                .iter()
                .zip(reference.as_raw())
                .all(|(a, b)| a.abs_diff(*b) <= 1));
            assert!(decode_jpeg(&bytes[..bytes.len() - 2]).is_err());
            let mut short = bytes[..bytes.len() - 12].to_vec();
            short.extend_from_slice(&[0xff, 0xd9]);
            assert!(decode_jpeg(&short).is_err());
        }
    }

    fn make_png(
        width: u32,
        height: u32,
        depth: u8,
        color: u8,
        chunks: &[(&[u8; 4], &[u8])],
        raw: &[u8],
    ) -> Vec<u8> {
        let mut bytes = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut header = width.to_be_bytes().to_vec();
        header.extend_from_slice(&height.to_be_bytes());
        header.extend_from_slice(&[depth, color, 0, 0, 0]);
        png::chunk::write_chunk(&mut bytes, b"IHDR", &header);
        for (kind, data) in chunks {
            png::chunk::write_chunk(&mut bytes, kind, data);
        }
        png::chunk::write_chunk(&mut bytes, b"IDAT", &pixo::compress::deflate_zlib(raw, 6));
        png::chunk::write_chunk(&mut bytes, b"IEND", &[]);
        bytes
    }

    #[test]
    fn transparent_key_is_compared_before_downsampling() {
        let bytes = make_png(2, 1, 16, 0, &[(b"tRNS", &[7, 5])], &[0, 7, 5, 7, 6]);
        let img = decode_png(&bytes).unwrap();
        assert_eq!(img.color_type, ColorType::GrayAlpha);
        assert_eq!(img.pixels, [7, 0, 7, 255]);
        let bytes = make_png(3, 1, 2, 0, &[(b"tRNS", &[0, 2])], &[0, 0b01101100]);
        assert_eq!(
            decode_png(&bytes).unwrap().pixels,
            [85, 255, 170, 0, 255, 255]
        );
        let bytes = make_png(1, 1, 8, 2, &[(b"tRNS", &[0, 1, 0, 2, 0, 3])], &[0, 1, 2, 3]);
        assert_eq!(decode_png(&bytes).unwrap().pixels, [1, 2, 3, 0]);
    }

    #[test]
    fn malformed_png_structure_and_dimensions_are_rejected() {
        for bytes in [
            make_png(1, 1, 8, 0, &[(b"ABCD", &[])], &[0, 1]),
            make_png(1, 1, 8, 0, &[(b"IHDR", &[0; 13])], &[0, 1]),
            make_png(1, 1, 8, 3, &[(b"PLTE", &[0; 3])], &[0, 1]),
            make_png(1, 1, 8, 0, &[], &[0; 2048]),
            make_png(65536, 65536, 8, 6, &[], &[0]),
        ] {
            assert!(decode_png(&bytes).is_err());
        }
    }
}

#[test]
fn optimal_deflate_handles_a_one_byte_final_block() {
    use rand::{RngCore, SeedableRng};
    use std::io::Read;
    let mut data = vec![0; (1 << 20) + 1];
    rand::rngs::StdRng::seed_from_u64(23).fill_bytes(&mut data);
    let compressed = pixo::compress::deflate::deflate_optimal(&data, 1);
    let mut decoded = Vec::new();
    flate2::read::DeflateDecoder::new(&compressed[..])
        .read_to_end(&mut decoded)
        .unwrap();
    assert!(data == decoded);
}

#[test]
fn quantization_represents_all_channels_and_periodic_patterns() {
    use rand::{RngCore, SeedableRng};
    let mut pixels = vec![0; 128 * 128 * 3];
    rand::rngs::StdRng::seed_from_u64(37).fill_bytes(&mut pixels);
    for (input, w, h) in [
        (pixels, 128, 128),
        ([255, 0, 0, 0, 0, 255].repeat(50000), 500, 200),
    ] {
        let opts = PngOptions::builder(w, h)
            .color_type(ColorType::Rgb)
            .quantization_mode(QuantizationMode::Force)
            .build();
        let bytes = png::encode(&input, &opts).unwrap();
        let output = image::load_from_memory(&bytes).unwrap().into_rgb8();
        for channel in 0..3 {
            let error: u64 = input
                .as_chunks::<3>()
                .0
                .iter()
                .zip(output.pixels())
                .map(|(p, q)| u64::from(p[channel].abs_diff(q[channel])))
                .sum();
            let mean = error as f64 / (w * h) as f64;
            assert!(
                mean < 18.0,
                "{w}×{h} channel {channel} mean absolute error {mean}"
            );
        }
    }
}
