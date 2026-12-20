//! Offline end-to-end measurements. See BENCHMARKS.md for build instructions.
use pixo::{decode, jpeg, png, resize, ColorType, ResizeOptions};
use std::{fs, hint::black_box, time::Instant};

fn measure(label: &str, mut run: impl FnMut() -> Vec<u8>) {
    let reference = run();
    let mut samples = [0.; 5];
    for time in &mut samples {
        let start = Instant::now();
        let output = black_box(run());
        *time = start.elapsed().as_secs_f64() * 1000.;
        assert_eq!(output, reference);
    }
    samples.sort_by(f64::total_cmp);
    println!(
        "{label:<32} {:10.3} ms {:10} bytes {:08x}",
        samples[2],
        reference.len(),
        pixo::compress::crc32::crc32(&reference)
    );
}

fn main() {
    let mut state = 41u32;
    for size in [32, 128, 512] {
        let pixels: Vec<u8> = (0..size * size * 3)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state as u8
            })
            .collect();
        let opts = png::PngOptions::builder(size, size)
            .color_type(ColorType::Rgb)
            .lossy(true)
            .quantization_mode(png::QuantizationMode::Force)
            .build();
        measure(&format!("lossy PNG {size}"), || {
            png::encode(&pixels, &opts).unwrap()
        });
    }
    for file in [
        "browser.jpg",
        "avatar-color.png",
        "rocket.png",
        "playground.png",
    ] {
        let bytes = fs::read(format!("tests/fixtures/{file}")).unwrap();
        if file.ends_with(".jpg") {
            measure(file, || decode::decode_jpeg(&bytes).unwrap().pixels);
        } else {
            measure(file, || decode::decode_png(&bytes).unwrap().pixels);
        }
    }
    let image = decode::decode_png(&fs::read("tests/fixtures/rocket.png").unwrap()).unwrap();
    let (w, h) = (image.width, image.height);
    let png = png::PngOptions::builder(w, h)
        .preset(1)
        .color_type(image.color_type)
        .build();
    measure("balanced PNG rocket", || {
        png::encode(&image.pixels, &png).unwrap()
    });
    let jpg = jpeg::JpegOptions::balanced(w, h, 85);
    measure("balanced JPEG rocket", || {
        jpeg::encode(&image.pixels, &jpg).unwrap()
    });
    for factor in [1, 2] {
        let opts = ResizeOptions::builder(w, h)
            .dst(w / factor, h / factor)
            .color_type(image.color_type)
            .algorithm(resize::ResizeAlgorithm::Lanczos3)
            .build();
        measure(&format!("Lanczos rocket 1/{factor}"), || {
            resize::resize(&image.pixels, &opts).unwrap()
        });
    }
}
