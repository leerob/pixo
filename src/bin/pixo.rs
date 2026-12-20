//! pixo CLI - Image compression tool
//!
//! A command-line interface for the pixo image compression library.
//! Supports PNG, JPEG, and PPM/PGM input formats.

use std::fs::{self, File};
use std::io::{self, BufRead, Read, Write};
use std::path::PathBuf;
use std::time::Instant;

use clap::{Parser, ValueEnum};

use pixo::decode::{decode_jpeg as pixo_decode_jpeg, decode_png as pixo_decode_png};
use pixo::decode::{MAX_INPUT_BYTES, MAX_PIXELS};
use pixo::jpeg::{JpegOptions, Subsampling};
use pixo::png::{FilterStrategy, PngOptions};
use pixo::ColorType;

/// A minimal-dependency, high-performance image compression tool.
///
/// Supports PNG, JPEG, and PPM/PGM input formats.
#[derive(Parser, Debug)]
#[command(name = "pixo")]
#[command(author, version, about, long_about = None)]
#[command(after_help = "\
EXAMPLES:
    pixo photo.png -o photo.jpg              Convert PNG to JPEG
    pixo photo.png -o photo.jpg -q 90        JPEG with higher quality
    pixo input.jpg -o output.png -c 9        Maximum PNG compression
    pixo image.png --preset max               Maximum compression preset
    pixo photo.png -o gray.jpg --grayscale   Convert to grayscale
    pixo photo.png -v                        Verbose output with timing

More info: https://github.com/leerob/pixo/blob/main/docs/cli.md")]
struct Args {
    /// Input image file (PNG, JPEG, PPM, or PGM)
    #[arg(value_name = "INPUT")]
    input: PathBuf,

    /// Output file path (format detected from extension)
    #[arg(short, long, value_name = "OUTPUT")]
    output: Option<PathBuf>,

    /// Output format (overrides extension detection)
    #[arg(short, long, value_enum)]
    format: Option<OutputFormat>,

    /// JPEG quality (1-100, higher = better quality)
    #[arg(short, long, default_value = "85", value_parser = clap::value_parser!(u8).range(1..=100))]
    quality: u8,
    /// Optimize JPEG Huffman tables (smaller files, slower)
    #[arg(long, default_value_t = false)]
    jpeg_optimize_huffman: bool,
    /// JPEG restart interval in MCUs (0 to disable, 1-65535 to enable). Use to improve error resilience.
    #[arg(
        long,
        value_parser = clap::value_parser!(u16).range(0..=65535),
        default_value = "0"
    )]
    jpeg_restart_interval: u16,

    /// PNG compression level (1-9, higher = smaller file)
    #[arg(short = 'c', long, value_parser = clap::value_parser!(u8).range(1..=9))]
    compression: Option<u8>,

    /// JPEG chroma subsampling
    #[arg(long, value_enum)]
    subsampling: Option<SubsamplingArg>,

    /// PNG filter strategy
    #[arg(long, value_enum)]
    filter: Option<FilterArg>,

    /// Compression preset (applies to both PNG and JPEG)
    #[arg(long, value_enum)]
    preset: Option<PresetArg>,

    /// Optimize fully transparent pixels by zeroing color channels (PNG)
    #[arg(long, default_value_t = false)]
    png_optimize_alpha: bool,

    /// Reduce color type when lossless-safe (e.g., RGBA→RGB/GrayAlpha, RGB→Gray)
    #[arg(long, default_value_t = false)]
    png_reduce_color: bool,

    /// Strip non-critical metadata (tEXt/zTXt/iTXt/tIME) from PNG output
    #[arg(long, default_value_t = false)]
    png_strip_metadata: bool,

    /// Convert to grayscale
    #[arg(long)]
    grayscale: bool,

    /// Show verbose output
    #[arg(short, long)]
    verbose: bool,

    /// Suppress all output except errors
    #[arg(long)]
    quiet: bool,

    /// Output results as JSON (for scripting)
    #[arg(long)]
    json: bool,

    /// Preview the operation without writing any files
    #[arg(long, short = 'n')]
    dry_run: bool,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum OutputFormat {
    /// PNG format (lossless)
    Png,
    /// JPEG format (lossy)
    Jpeg,
    /// JPEG format (alias for jpeg)
    Jpg,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum SubsamplingArg {
    /// 4:4:4 - No subsampling (best quality)
    S444,
    /// 4:2:0 - 2x2 chroma downsample (smaller file)
    S420,
}

impl From<SubsamplingArg> for Subsampling {
    fn from(arg: SubsamplingArg) -> Self {
        match arg {
            SubsamplingArg::S444 => Subsampling::S444,
            SubsamplingArg::S420 => Subsampling::S420,
        }
    }
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum FilterArg {
    /// No filter (fastest)
    None,
    /// Sub filter
    Sub,
    /// Up filter
    Up,
    /// Average filter
    Average,
    /// Paeth filter
    Paeth,
    /// Min-sum filter selection (oxipng-style)
    Minsum,
    /// Adaptive filter selection (best compression)
    Adaptive,
    /// Adaptive with reduced trials and early cutoffs (faster)
    AdaptiveFast,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
enum PresetArg {
    /// Fast encoding (PNG: level 2, AdaptiveFast; JPEG: baseline)
    Fast,
    /// Balanced (PNG: level 6, Adaptive; JPEG: optimized Huffman)
    Balanced,
    /// Maximum compression (PNG: level 9, MinSum; JPEG: progressive + trellis)
    Max,
}

impl FilterArg {
    fn to_strategy(self) -> FilterStrategy {
        match self {
            FilterArg::None => FilterStrategy::None,
            FilterArg::Sub => FilterStrategy::Sub,
            FilterArg::Up => FilterStrategy::Up,
            FilterArg::Average => FilterStrategy::Average,
            FilterArg::Paeth => FilterStrategy::Paeth,
            FilterArg::Minsum => FilterStrategy::MinSum,
            FilterArg::Adaptive => FilterStrategy::Adaptive,
            FilterArg::AdaptiveFast => FilterStrategy::AdaptiveFast,
        }
    }
}

/// Decoded image data.
struct DecodedImage {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
    color_type: ColorType,
    input_format: &'static str,
}

/// Bound both file and piped input before decoding.
fn read_input(reader: impl Read) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut data = Vec::new();
    reader
        .take(MAX_INPUT_BYTES as u64 + 1)
        .read_to_end(&mut data)?;
    if data.len() > MAX_INPUT_BYTES {
        return Err("Input exceeds 256 MiB".into());
    }
    Ok(data)
}

/// Read next whitespace-delimited token, skipping comments.
fn read_token<R: BufRead>(reader: &mut R, token: &mut String) -> std::io::Result<()> {
    token.clear();
    let mut in_comment = false;

    loop {
        let mut byte = [0u8; 1];
        if reader.read(&mut byte)? == 0 {
            break;
        }

        let ch = byte[0] as char;

        if in_comment {
            if ch == '\n' {
                in_comment = false;
            }
            continue;
        }

        if ch == '#' {
            in_comment = true;
            continue;
        }

        if ch.is_ascii_whitespace() {
            if !token.is_empty() {
                break;
            }
            continue;
        }

        if token.len() >= 32 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "PNM token too long",
            ));
        }
        token.push(ch);
    }

    Ok(())
}

/// Detect format from raw bytes
fn detect_format_from_bytes(data: &[u8]) -> Result<&'static str, Box<dyn std::error::Error>> {
    if data.len() < 8 {
        return Err("Input too small to detect format".into());
    }

    // PNG: 89 50 4E 47 0D 0A 1A 0A
    if data.starts_with(&[0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]) {
        return Ok("png");
    }

    // JPEG: FF D8 FF
    if data.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return Ok("jpeg");
    }

    // PPM: P6
    if data.starts_with(b"P6") {
        return Ok("ppm");
    }

    // PGM: P5
    if data.starts_with(b"P5") {
        return Ok("pgm");
    }

    Err("Unknown image format. Supported: PNG, JPEG, PPM (P6), PGM (P5)".into())
}

fn load_image_from_bytes(data: Vec<u8>) -> Result<DecodedImage, Box<dyn std::error::Error>> {
    let format = detect_format_from_bytes(&data)?;

    match format {
        "png" => decode_png_from_bytes(data),
        "jpeg" => decode_jpeg_from_bytes(data),
        "ppm" | "pgm" => decode_pnm_from_bytes(data, format),
        _ => Err(format!("Unsupported format: {format}").into()),
    }
}

fn decode_png_from_bytes(data: Vec<u8>) -> Result<DecodedImage, Box<dyn std::error::Error>> {
    let img = pixo_decode_png(&data)?;

    Ok(DecodedImage {
        width: img.width,
        height: img.height,
        pixels: img.pixels,
        color_type: img.color_type,
        input_format: "PNG",
    })
}

fn decode_jpeg_from_bytes(data: Vec<u8>) -> Result<DecodedImage, Box<dyn std::error::Error>> {
    let img = pixo_decode_jpeg(&data)?;

    Ok(DecodedImage {
        width: img.width,
        height: img.height,
        pixels: img.pixels,
        color_type: img.color_type,
        input_format: "JPEG",
    })
}

fn decode_pnm_from_bytes(
    data: Vec<u8>,
    format_hint: &str,
) -> Result<DecodedImage, Box<dyn std::error::Error>> {
    let mut reader = &data[..];

    // Read magic number
    let mut magic = String::new();
    read_token(&mut reader, &mut magic)?;

    let (color_type, input_format) = match magic.as_str() {
        "P5" => (ColorType::Gray, "PGM"),
        "P6" => (ColorType::Rgb, "PPM"),
        _ => {
            return Err(
                format!("Unsupported format '{magic}'. Expected P5 (PGM) or P6 (PPM)").into(),
            )
        }
    };

    // Validate format hint matches
    if (format_hint == "ppm" && magic != "P6") || (format_hint == "pgm" && magic != "P5") {
        return Err(format!("Format mismatch: expected {format_hint}, got {magic}").into());
    }

    // Read dimensions
    let mut token = String::new();

    read_token(&mut reader, &mut token)?;
    let width: u32 = token.parse()?;

    token.clear();
    read_token(&mut reader, &mut token)?;
    let height: u32 = token.parse()?;

    token.clear();
    read_token(&mut reader, &mut token)?;
    let max_val: u32 = token.parse()?;

    if max_val != 255 {
        return Err(format!("Unsupported max value {max_val}. Only 8-bit (255) supported").into());
    }

    let count = u64::from(width) * u64::from(height);
    if count == 0 || count > MAX_PIXELS {
        return Err("Invalid or excessive PNM dimensions".into());
    }
    let size = count as usize * color_type.bytes_per_pixel();
    let pixels = reader.get(..size).ok_or("Truncated PNM pixels")?.to_vec();

    Ok(DecodedImage {
        width,
        height,
        pixels,
        color_type,
        input_format,
    })
}

fn to_grayscale(pixels: &[u8], color_type: ColorType) -> Vec<u8> {
    match color_type {
        ColorType::Gray => pixels.to_vec(),
        ColorType::GrayAlpha => pixels.iter().step_by(2).copied().collect(),
        ColorType::Rgb => pixels
            .as_chunks::<3>()
            .0
            .iter()
            .map(|rgb| {
                // ITU-R BT.601 luma coefficients
                let r = rgb[0] as u32;
                let g = rgb[1] as u32;
                let b = rgb[2] as u32;
                ((77 * r + 150 * g + 29 * b + 128) >> 8) as u8
            })
            .collect(),
        ColorType::Rgba => pixels
            .as_chunks::<4>()
            .0
            .iter()
            .map(|rgba| {
                let r = rgba[0] as u32;
                let g = rgba[1] as u32;
                let b = rgba[2] as u32;
                ((77 * r + 150 * g + 29 * b + 128) >> 8) as u8
            })
            .collect(),
    }
}

fn rgba_to_rgb(pixels: &[u8]) -> Vec<u8> {
    pixels
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|rgba| [rgba[0], rgba[1], rgba[2]])
        .collect()
}

fn gray_alpha_to_gray(pixels: &[u8]) -> Vec<u8> {
    pixels.iter().step_by(2).copied().collect()
}

fn main() {
    // Show concise help if no arguments provided
    if std::env::args().len() == 1 {
        print_concise_help();
        std::process::exit(0);
    }

    if let Err(e) = run() {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}

fn print_concise_help() {
    eprintln!("pixo - A minimal-dependency, high-performance image compression tool");
    eprintln!();
    eprintln!("USAGE:");
    eprintln!("    pixo <INPUT> [OPTIONS]");
    eprintln!();
    eprintln!("EXAMPLES:");
    eprintln!("    pixo photo.png -o photo.jpg         Convert PNG to JPEG");
    eprintln!("    pixo photo.png -o photo.jpg -q 90   JPEG with higher quality");
    eprintln!("    pixo input.jpg -o output.png -c 9   Maximum PNG compression");
    eprintln!();
    eprintln!("For more options, run: pixo --help");
}

// Paths may contain quotes, newlines and other control characters.
fn escape_json(value: &str) -> String {
    use std::fmt::Write;
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '"' | '\\' => {
                out.push('\\');
                out.push(ch);
            }
            '\0'..='\x1f' => write!(out, "\\u{:04x}", ch as u32).unwrap(),
            _ => out.push(ch),
        }
    }
    out
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    let is_stdin = args.input.as_os_str() == "-";
    let is_stdout = args
        .output
        .as_ref()
        .map(|p| p.as_os_str() == "-")
        .unwrap_or(false);

    // Load input image
    let start = Instant::now();
    let data = if is_stdin {
        read_input(io::stdin().lock())?
    } else {
        read_input(
            File::open(&args.input)
                .map_err(|e| format!("Cannot open '{}': {e}", args.input.display()))?,
        )?
    };
    let input_size = data.len() as u64;
    let img = load_image_from_bytes(data)?;
    let load_time = start.elapsed();

    let width = img.width;
    let height = img.height;
    let input_format = img.input_format;

    if args.verbose {
        let input = &args.input;
        let ct = img.color_type;
        eprintln!("Loaded: {input:?}");
        eprintln!("  Input format: {input_format}");
        eprintln!("  Dimensions: {width}x{height}");
        eprintln!("  Color type: {ct:?}");
        eprintln!("  Load time: {load_time:.2?}");
    }

    // Determine output format
    // When reading from stdin, output must be specified
    let output_path = if is_stdin {
        args.output.clone().ok_or(
            "When reading from stdin (-), you must specify an output file with -o/--output",
        )?
    } else {
        args.output.clone().unwrap_or_else(|| {
            let mut path = args.input.clone();
            let ext = match determine_format(&args) {
                OutputFormat::Png => "png",
                OutputFormat::Jpeg | OutputFormat::Jpg => "jpg",
            };
            path.set_extension(format!("compressed.{ext}"));
            path
        })
    };

    let format = args.format.unwrap_or_else(|| {
        // When writing to stdout, require explicit format
        if is_stdout {
            return OutputFormat::Jpeg; // Default to JPEG for stdout
        }
        output_path
            .extension()
            .and_then(|e| e.to_str())
            .and_then(|e| match e.to_lowercase().as_str() {
                "png" => Some(OutputFormat::Png),
                "jpg" | "jpeg" => Some(OutputFormat::Jpeg),
                _ => None,
            })
            .unwrap_or(OutputFormat::Jpeg)
    });

    // Convert to appropriate color format
    let (pixels, color_type) = if args.grayscale {
        (to_grayscale(&img.pixels, img.color_type), ColorType::Gray)
    } else {
        match format {
            OutputFormat::Png => {
                // PNG supports all color types
                (img.pixels, img.color_type)
            }
            OutputFormat::Jpeg | OutputFormat::Jpg => {
                // JPEG only supports Gray and RGB
                match img.color_type {
                    ColorType::Gray => (img.pixels, ColorType::Gray),
                    ColorType::GrayAlpha => (gray_alpha_to_gray(&img.pixels), ColorType::Gray),
                    ColorType::Rgb => (img.pixels, ColorType::Rgb),
                    ColorType::Rgba => (rgba_to_rgb(&img.pixels), ColorType::Rgb),
                }
            }
        }
    };

    // Encode
    let encode_start = Instant::now();
    let mut output_data = Vec::new();
    match format {
        OutputFormat::Png => {
            // Start with preset if specified, then apply explicit CLI overrides
            let mut builder = PngOptions::builder(width, height).color_type(color_type);

            if let Some(preset) = args.preset {
                let preset_id = match preset {
                    PresetArg::Fast => 0,
                    PresetArg::Balanced => 1,
                    PresetArg::Max => 2,
                };
                builder = builder.preset(preset_id);
            }

            // Explicit CLI arguments override preset values (only if specified)
            if let Some(level) = args.compression {
                builder = builder.compression_level(level);
            } else if args.preset.is_none() {
                // No preset and no explicit compression: use default level 2
                builder = builder.compression_level(2);
            }

            if let Some(filter) = args.filter {
                builder = builder.filter_strategy(filter.to_strategy());
            } else if args.preset.is_none() {
                // No preset and no explicit filter: use default AdaptiveFast
                builder = builder.filter_strategy(FilterStrategy::AdaptiveFast);
            }

            if args.png_reduce_color {
                builder = builder.reduce_color_type(true).reduce_palette(true);
            }
            if args.png_strip_metadata {
                builder = builder.strip_metadata(true);
            }
            let options = builder
                .optimize_alpha(args.png_optimize_alpha)
                .verbose_filter_log(args.verbose)
                .build();

            if args.verbose {
                eprintln!(
                    "PNG options: preset={:?}, level={}, filter={:?}, optimize_alpha={}, reduce_color_type={}, reduce_palette={}, strip_metadata={}",
                    args.preset,
                    options.compression_level,
                    options.filter_strategy,
                    options.optimize_alpha,
                    options.reduce_color_type,
                    options.reduce_palette,
                    options.strip_metadata
                );
            }

            pixo::png::encode_into(&mut output_data, &pixels, &options)?
        }
        OutputFormat::Jpeg | OutputFormat::Jpg => {
            // Start with preset if specified, otherwise use defaults
            let preset_id = args.preset.map(|p| match p {
                PresetArg::Fast => 0,
                PresetArg::Balanced => 1,
                PresetArg::Max => 2,
            });

            let base_options = if let Some(id) = preset_id {
                JpegOptions::from_preset(width, height, args.quality, id)
            } else {
                JpegOptions::builder(width, height)
                    .quality(args.quality)
                    .build()
            };

            // Apply explicit CLI flags (override preset values)
            let options = JpegOptions::builder(width, height)
                .color_type(color_type)
                .quality(args.quality)
                .subsampling(
                    args.subsampling
                        .map_or(base_options.subsampling, Into::into),
                )
                .restart_interval(if args.jpeg_restart_interval == 0 {
                    base_options.restart_interval
                } else {
                    Some(args.jpeg_restart_interval)
                })
                .optimize_huffman(args.jpeg_optimize_huffman || base_options.optimize_huffman)
                .progressive(base_options.progressive)
                .trellis_quant(base_options.trellis_quant)
                .build();

            if args.verbose {
                eprintln!(
                    "JPEG options: preset={:?}, quality={}, subsampling={:?}, restart_interval={:?}, optimize_huffman={}, progressive={}, trellis={}",
                    args.preset,
                    options.quality,
                    options.subsampling,
                    options.restart_interval,
                    options.optimize_huffman,
                    options.progressive,
                    options.trellis_quant
                );
            }
            pixo::jpeg::encode_into(&mut output_data, &pixels, &options)?
        }
    };
    let encode_time = encode_start.elapsed();

    // Report results
    let output_size = output_data.len() as u64;
    let ratio = if input_size > 0 {
        (output_size as f64 / input_size as f64) * 100.0
    } else {
        0.0
    };

    let input_display = if is_stdin {
        "<stdin>".to_string()
    } else {
        args.input.display().to_string()
    };
    let output_display = if is_stdout {
        "<stdout>".to_string()
    } else {
        output_path.display().to_string()
    };

    let report = || {
        let input = escape_json(&input_display);
        let output = escape_json(&output_display);
        let dry = if args.dry_run {
            r#""dry_run":true,"#
        } else {
            ""
        };
        format!(
            r#"{{{dry}"input":"{input}","output":"{output}","input_size":{input_size},"output_size":{output_size},"ratio":{ratio:.1}}}"#
        )
    };

    // Write output (unless dry-run)
    if args.dry_run {
        if !args.quiet {
            if args.json {
                println!("{}", report());
            } else {
                eprintln!("Dry run: would write to {output_display}");
                println!(
                    "{} -> {} ({:.1}%)",
                    format_size(input_size),
                    format_size(output_size),
                    ratio
                );
            }
        }
        return Ok(());
    }

    // Write output
    if is_stdout {
        io::stdout()
            .write_all(&output_data)
            .map_err(|e| format!("Can't write to stdout: {e}"))?;
    } else {
        fs::write(&output_path, &output_data).map_err(|e| {
            format!(
                "Can't write to '{}': {}. Check that the directory exists and is writable.",
                output_path.display(),
                e
            )
        })?;
    }

    // Output results (to stderr if writing to stdout, to avoid mixing with output data)
    let print_results = |msg: &str| {
        if is_stdout {
            eprintln!("{msg}");
        } else {
            println!("{msg}");
        }
    };

    if args.json {
        print_results(&report());
    } else if args.verbose {
        eprintln!("Output: {output_display}");
        eprintln!("  Encode time: {encode_time:.2?}");
        eprintln!(
            "  Size: {} -> {} ({:.1}%)",
            format_size(input_size),
            format_size(output_size),
            ratio
        );
    } else if !args.quiet {
        print_results(&format!(
            "{} -> {} ({:.1}%)",
            format_size(input_size),
            format_size(output_size),
            ratio
        ));
    }

    Ok(())
}

fn determine_format(args: &Args) -> OutputFormat {
    args.format.unwrap_or_else(|| {
        args.output
            .as_ref()
            .and_then(|p| p.extension())
            .and_then(|e| e.to_str())
            .and_then(|e| match e.to_lowercase().as_str() {
                "png" => Some(OutputFormat::Png),
                "jpg" | "jpeg" => Some(OutputFormat::Jpeg),
                _ => None,
            })
            .unwrap_or(OutputFormat::Jpeg)
    })
}

fn format_size(bytes: u64) -> String {
    const KB: u64 = 1024;
    const MB: u64 = KB * 1024;

    if bytes >= MB {
        let mb = bytes as f64 / MB as f64;
        format!("{mb:.2} MB")
    } else if bytes >= KB {
        let kb = bytes as f64 / KB as f64;
        format!("{kb:.2} KB")
    } else {
        format!("{bytes} B")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    // ===== format_size tests =====

    #[test]
    fn test_format_size_bytes() {
        assert_eq!(format_size(0), "0 B");
        assert_eq!(format_size(1), "1 B");
        assert_eq!(format_size(512), "512 B");
        assert_eq!(format_size(1023), "1023 B");
    }

    #[test]
    fn test_format_size_kilobytes() {
        assert_eq!(format_size(1024), "1.00 KB");
        assert_eq!(format_size(1536), "1.50 KB");
        assert_eq!(format_size(10240), "10.00 KB");
        assert_eq!(format_size(1048575), "1024.00 KB");
    }

    #[test]
    fn test_format_size_megabytes() {
        assert_eq!(format_size(1048576), "1.00 MB");
        assert_eq!(format_size(1572864), "1.50 MB");
        assert_eq!(format_size(10485760), "10.00 MB");
    }

    // ===== to_grayscale tests =====

    #[test]
    fn test_to_grayscale_from_gray() {
        let pixels = vec![100, 150, 200];
        let result = to_grayscale(&pixels, ColorType::Gray);
        assert_eq!(result, pixels); // Should be unchanged
    }

    #[test]
    fn test_to_grayscale_from_gray_alpha() {
        let pixels = vec![100, 255, 150, 128, 200, 64];
        let result = to_grayscale(&pixels, ColorType::GrayAlpha);
        assert_eq!(result, vec![100, 150, 200]); // Alpha stripped
    }

    #[test]
    fn test_to_grayscale_from_rgb() {
        // Pure red, green, blue
        let pixels = vec![255, 0, 0, 0, 255, 0, 0, 0, 255];
        let result = to_grayscale(&pixels, ColorType::Rgb);
        assert_eq!(result.len(), 3);
        // Check approximate values based on ITU-R BT.601 coefficients
        assert!(result[0] > 70 && result[0] < 80); // Red contribution ~77
        assert!(result[1] > 145 && result[1] < 155); // Green contribution ~150
        assert!(result[2] > 25 && result[2] < 35); // Blue contribution ~29
    }

    #[test]
    fn test_to_grayscale_from_rgba() {
        let pixels = vec![255, 0, 0, 255, 0, 255, 0, 255]; // Red, Green with full alpha
        let result = to_grayscale(&pixels, ColorType::Rgba);
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn test_to_grayscale_white() {
        // White should remain close to white
        let pixels = vec![255, 255, 255];
        let result = to_grayscale(&pixels, ColorType::Rgb);
        assert_eq!(result[0], 255);
    }

    #[test]
    fn test_to_grayscale_black() {
        let pixels = vec![0, 0, 0];
        let result = to_grayscale(&pixels, ColorType::Rgb);
        assert_eq!(result[0], 0);
    }

    // ===== rgba_to_rgb tests =====

    #[test]
    fn test_rgba_to_rgb() {
        let pixels = vec![255, 128, 64, 255, 0, 100, 200, 128];
        let result = rgba_to_rgb(&pixels);
        assert_eq!(result, vec![255, 128, 64, 0, 100, 200]);
    }

    #[test]
    fn test_rgba_to_rgb_empty() {
        let pixels: Vec<u8> = vec![];
        let result = rgba_to_rgb(&pixels);
        assert!(result.is_empty());
    }

    // ===== gray_alpha_to_gray tests =====

    #[test]
    fn test_gray_alpha_to_gray() {
        let pixels = vec![100, 255, 150, 128, 200, 0];
        let result = gray_alpha_to_gray(&pixels);
        assert_eq!(result, vec![100, 150, 200]);
    }

    #[test]
    fn test_gray_alpha_to_gray_empty() {
        let pixels: Vec<u8> = vec![];
        let result = gray_alpha_to_gray(&pixels);
        assert!(result.is_empty());
    }

    // ===== detect_format_from_bytes tests =====

    #[test]
    fn test_detect_format_png() {
        let png_header = vec![0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];
        assert_eq!(detect_format_from_bytes(&png_header).unwrap(), "png");
    }

    #[test]
    fn test_detect_format_jpeg() {
        let jpeg_header = vec![0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 0x4A, 0x46];
        assert_eq!(detect_format_from_bytes(&jpeg_header).unwrap(), "jpeg");
    }

    #[test]
    fn test_detect_format_ppm() {
        let ppm_header = b"P6\n10 10\n255\n".to_vec();
        assert_eq!(detect_format_from_bytes(&ppm_header).unwrap(), "ppm");
    }

    #[test]
    fn test_detect_format_pgm() {
        let pgm_header = b"P5\n10 10\n255\n".to_vec();
        assert_eq!(detect_format_from_bytes(&pgm_header).unwrap(), "pgm");
    }

    #[test]
    fn test_detect_format_too_small() {
        let small = vec![0x89, 0x50];
        assert!(detect_format_from_bytes(&small).is_err());
    }

    #[test]
    fn test_detect_format_unknown() {
        let unknown = vec![0x00, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07];
        assert!(detect_format_from_bytes(&unknown).is_err());
    }

    // ===== read_token tests =====

    #[test]
    fn test_read_token_simple() {
        let data = b"hello world";
        let mut reader = Cursor::new(data.as_slice());
        let mut token = String::new();
        read_token(&mut reader, &mut token).unwrap();
        assert_eq!(token, "hello");
    }

    #[test]
    fn test_read_token_with_leading_whitespace() {
        let data = b"   hello";
        let mut reader = Cursor::new(data.as_slice());
        let mut token = String::new();
        read_token(&mut reader, &mut token).unwrap();
        assert_eq!(token, "hello");
    }

    #[test]
    fn test_read_token_with_comment() {
        let data = b"# this is a comment\nhello";
        let mut reader = Cursor::new(data.as_slice());
        let mut token = String::new();
        read_token(&mut reader, &mut token).unwrap();
        assert_eq!(token, "hello");
    }

    #[test]
    fn test_read_token_multiple_tokens() {
        let data = b"hello world foo";
        let mut reader = Cursor::new(data.as_slice());
        let mut token = String::new();

        read_token(&mut reader, &mut token).unwrap();
        assert_eq!(token, "hello");

        token.clear();
        read_token(&mut reader, &mut token).unwrap();
        assert_eq!(token, "world");

        token.clear();
        read_token(&mut reader, &mut token).unwrap();
        assert_eq!(token, "foo");
    }

    #[test]
    fn test_read_token_numbers() {
        let data = b"640 480 255";
        let mut reader = Cursor::new(data.as_slice());
        let mut token = String::new();

        read_token(&mut reader, &mut token).unwrap();
        assert_eq!(token.parse::<u32>().unwrap(), 640);

        token.clear();
        read_token(&mut reader, &mut token).unwrap();
        assert_eq!(token.parse::<u32>().unwrap(), 480);
    }

    // ===== SubsamplingArg conversion tests =====

    #[test]
    fn test_subsampling_arg_to_subsampling() {
        let s444: Subsampling = SubsamplingArg::S444.into();
        assert!(matches!(s444, Subsampling::S444));

        let s420: Subsampling = SubsamplingArg::S420.into();
        assert!(matches!(s420, Subsampling::S420));
    }

    // ===== FilterArg conversion tests =====

    #[test]
    fn test_filter_arg_to_strategy() {
        assert!(matches!(
            FilterArg::None.to_strategy(),
            FilterStrategy::None
        ));
        assert!(matches!(FilterArg::Sub.to_strategy(), FilterStrategy::Sub));
        assert!(matches!(FilterArg::Up.to_strategy(), FilterStrategy::Up));
        assert!(matches!(
            FilterArg::Average.to_strategy(),
            FilterStrategy::Average
        ));
        assert!(matches!(
            FilterArg::Paeth.to_strategy(),
            FilterStrategy::Paeth
        ));
        assert!(matches!(
            FilterArg::Minsum.to_strategy(),
            FilterStrategy::MinSum
        ));
        assert!(matches!(
            FilterArg::Adaptive.to_strategy(),
            FilterStrategy::Adaptive
        ));
        assert!(matches!(
            FilterArg::AdaptiveFast.to_strategy(),
            FilterStrategy::AdaptiveFast
        ));
    }

    // ===== DecodedImage color type tests =====

    #[test]
    fn test_color_type_bytes_per_pixel() {
        assert_eq!(ColorType::Gray.bytes_per_pixel(), 1);
        assert_eq!(ColorType::GrayAlpha.bytes_per_pixel(), 2);
        assert_eq!(ColorType::Rgb.bytes_per_pixel(), 3);
        assert_eq!(ColorType::Rgba.bytes_per_pixel(), 4);
    }

    #[test]
    fn json_paths_escape_control_characters_and_quotes() {
        assert_eq!(
            super::escape_json("a\n\"\\\t.png"),
            r#"a\u000a\"\\\u0009.png"#
        );
    }
}
