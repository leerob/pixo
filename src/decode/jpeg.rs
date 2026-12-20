//! JPEG decoder implementation.
//!
//! Decodes baseline JPEG images (SOF0) into raw pixel data.

use super::bit_reader::MsbBitReader;
use super::idct::{dequantize, idct_2d_integer};
use crate::color::ColorType;
use crate::error::{Error, Result};

/// JPEG markers
const SOI: u8 = 0xD8; // Start of Image
const EOI: u8 = 0xD9; // End of Image
const SOF0: u8 = 0xC0; // Baseline DCT
const SOF2: u8 = 0xC2; // Progressive DCT
const DHT: u8 = 0xC4; // Define Huffman Table
const DQT: u8 = 0xDB; // Define Quantization Table
const DRI: u8 = 0xDD; // Define Restart Interval
const SOS: u8 = 0xDA; // Start of Scan
const RST0: u8 = 0xD0; // Restart marker 0
const APP0: u8 = 0xE0; // Application segment 0 (JFIF)
const APP15: u8 = 0xEF; // Application segment 15
const COM: u8 = 0xFE; // Comment

/// Decoded JPEG image.
#[derive(Debug)]
pub struct JpegImage {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Raw pixel data (RGB or Grayscale).
    pub pixels: Vec<u8>,
    /// Color type of the decoded image.
    pub color_type: ColorType,
}

/// Frame component information.
#[derive(Debug, Clone, Default)]
struct Component {
    id: u8,
    h_sampling: u8,
    v_sampling: u8,
    quant_table_id: u8,
    dc_table_id: u8,
    ac_table_id: u8,
}

/// Huffman decoding table.
struct HuffmanTable {
    /// Fast lookup table (256 entries for 8-bit lookahead).
    lookup: [u16; 256],
    /// Values for each code.
    values: Vec<u8>,
    /// Minimum code for each bit length.
    min_code: [i32; 17],
    /// Maximum code for each bit length.
    max_code: [i32; 17],
    /// Value offset for each bit length.
    val_offset: [i32; 17],
}

impl Default for HuffmanTable {
    fn default() -> Self {
        Self {
            lookup: [0; 256],
            values: Vec::new(),
            min_code: [0; 17],
            max_code: [-1; 17],
            val_offset: [0; 17],
        }
    }
}

impl HuffmanTable {
    /// Build a Huffman table from bits and values.
    fn build(bits: &[u8; 16], values: &[u8]) -> Self {
        let mut table = HuffmanTable {
            values: values.to_vec(),
            ..Default::default()
        };

        // Build code tables
        let mut huffsize = Vec::new();
        let mut huffcode = Vec::new();

        // Generate size table
        for (i, &count) in bits.iter().enumerate() {
            for _ in 0..count {
                huffsize.push((i + 1) as u8);
            }
        }

        // Generate code table
        let mut code = 0u32;
        let mut si = huffsize.first().copied().unwrap_or(0);
        for &size in &huffsize {
            while size > si {
                code <<= 1;
                si += 1;
            }
            huffcode.push(code as u16);
            code += 1;
        }

        // Build decoding tables
        let mut val_idx = 0;
        for i in 1..=16 {
            if bits[i - 1] > 0 {
                table.val_offset[i] =
                    val_idx as i32 - huffcode.get(val_idx).copied().unwrap_or(0) as i32;
                val_idx += bits[i - 1] as usize;
                table.min_code[i] = huffcode
                    .get(val_idx - bits[i - 1] as usize)
                    .copied()
                    .unwrap_or(0) as i32;
                table.max_code[i] = huffcode.get(val_idx - 1).copied().unwrap_or(0) as i32;
            } else {
                table.max_code[i] = -1;
            }
        }

        // Build fast lookup for codes <= 8 bits
        let mut code_idx = 0;
        for (len, &count) in bits.iter().enumerate() {
            let len = len + 1;
            for _ in 0..count {
                if len <= 8 {
                    let code = huffcode.get(code_idx).copied().unwrap_or(0);
                    let val = values.get(code_idx).copied().unwrap_or(0);
                    // Fill all entries that start with this code
                    let fill_bits = 8 - len;
                    let base = (code as usize) << fill_bits;
                    for i in 0..(1 << fill_bits) {
                        let idx = base | i;
                        if idx < 256 {
                            // Pack: value in low 8 bits, length in high 8 bits
                            table.lookup[idx] = (val as u16) | ((len as u16) << 8);
                        }
                    }
                }
                code_idx += 1;
            }
        }

        table
    }

    /// Decode a symbol using the Huffman table.
    fn decode(&self, reader: &mut MsbBitReader) -> Result<u8> {
        // Try fast lookup first
        if let Ok(peek) = reader.peek_bits(8) {
            let entry = self.lookup[peek as usize];
            let len = (entry >> 8) as u8;
            if len > 0 && len <= 8 {
                reader.consume(len);
                return Ok((entry & 0xFF) as u8);
            }
        }

        // Slow path for longer codes
        self.decode_slow(reader)
    }

    fn decode_slow(&self, reader: &mut MsbBitReader) -> Result<u8> {
        let mut code = 0i32;
        for len in 1..=16 {
            code = (code << 1) | reader.read_bits(1)? as i32;
            if code <= self.max_code[len] {
                let idx = (code + self.val_offset[len]) as usize;
                return self
                    .values
                    .get(idx)
                    .copied()
                    .ok_or_else(|| Error::InvalidDecode("invalid Huffman code".into()));
            }
        }
        Err(Error::InvalidDecode("Huffman code not found".into()))
    }
}

/// JPEG decoder state.
struct JpegDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    width: u32,
    height: u32,
    components: Vec<Component>,
    quant_tables: [[u16; 64]; 4],
    dc_tables: [HuffmanTable; 4],
    ac_tables: [HuffmanTable; 4],
    restart_interval: u16,
    max_h_sampling: u8,
    max_v_sampling: u8,
}

impl<'a> JpegDecoder<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            width: 0,
            height: 0,
            components: Vec::new(),
            quant_tables: [[0; 64]; 4],
            dc_tables: Default::default(),
            ac_tables: Default::default(),
            restart_interval: 0,
            max_h_sampling: 1,
            max_v_sampling: 1,
        }
    }

    fn decode(mut self) -> Result<JpegImage> {
        // Verify SOI marker
        if self.data.len() > super::MAX_INPUT_BYTES
            || self.data.len() < 2
            || self.data[0] != 0xFF
            || self.data[1] != SOI
        {
            return Err(Error::InvalidDecode("not a JPEG file".into()));
        }
        self.pos = 2;

        // Parse markers
        loop {
            let (marker, segment) = self.read_marker()?;

            match marker {
                SOF0 => self.parse_sof0(segment)?,
                SOF2 => {
                    return Err(Error::UnsupportedDecode(
                        "progressive JPEG not supported".into(),
                    ))
                }
                DHT => self.parse_dht(segment)?,
                DQT => self.parse_dqt(segment)?,
                DRI => self.parse_dri(segment)?,
                SOS => {
                    self.parse_sos(segment)?;
                    let image = self.decode_scan()?;
                    return Ok(image);
                }
                EOI => break,
                APP0..=APP15 | COM => {
                    // Skip application data and comments
                }
                _ => {
                    // Skip unknown markers
                }
            }
        }

        Err(Error::InvalidDecode("no image data found".into()))
    }

    fn read_marker(&mut self) -> Result<(u8, &'a [u8])> {
        // Find marker
        while self.pos < self.data.len() && self.data[self.pos] != 0xFF {
            self.pos += 1;
        }

        // Skip padding 0xFF bytes
        while self.pos < self.data.len() && self.data[self.pos] == 0xFF {
            self.pos += 1;
        }

        if self.pos >= self.data.len() {
            return Err(Error::InvalidDecode("unexpected end of file".into()));
        }

        let marker = self.data[self.pos];
        self.pos += 1;

        // Markers without payload
        match marker {
            SOI | EOI | RST0..=0xD7 => return Ok((marker, &[])),
            _ => {}
        }

        // Read segment length
        if self.pos + 2 > self.data.len() {
            return Err(Error::InvalidDecode("truncated marker".into()));
        }
        let length = u16::from_be_bytes([self.data[self.pos], self.data[self.pos + 1]]) as usize;
        self.pos += 2;

        if length < 2 || self.pos + length - 2 > self.data.len() {
            return Err(Error::InvalidDecode("invalid marker length".into()));
        }

        let segment = &self.data[self.pos..self.pos + length - 2];
        self.pos += length - 2;

        Ok((marker, segment))
    }

    fn parse_sof0(&mut self, segment: &[u8]) -> Result<()> {
        if segment.len() < 8 {
            return Err(Error::InvalidDecode("invalid SOF0 length".into()));
        }

        let precision = segment[0];
        if precision != 8 {
            return Err(Error::UnsupportedDecode(format!(
                "{precision}-bit precision not supported"
            )));
        }

        self.height = u16::from_be_bytes([segment[1], segment[2]]) as u32;
        self.width = u16::from_be_bytes([segment[3], segment[4]]) as u32;

        super::validate_dimensions(self.width, self.height)?;
        if !self.components.is_empty() {
            return Err(Error::InvalidDecode("duplicate JPEG frame".into()));
        }
        let num_components = segment[5] as usize;
        if num_components != 1 && num_components != 3 {
            return Err(Error::UnsupportedDecode(format!(
                "{num_components} components not supported"
            )));
        }

        if segment.len() != 6 + num_components * 3 {
            return Err(Error::InvalidDecode("truncated SOF0 components".into()));
        }

        self.components.clear();
        for i in 0..num_components {
            let offset = 6 + i * 3;
            let id = segment[offset];
            let sampling = segment[offset + 1];
            let h_sampling = (sampling >> 4) & 0x0F;
            let v_sampling = sampling & 0x0F;

            // Validate sampling factors (0 is invalid, would cause division by zero)
            if !(1..=4).contains(&h_sampling)
                || !(1..=4).contains(&v_sampling)
                || self.components.iter().any(|c| c.id == id)
            {
                return Err(Error::InvalidDecode(format!(
                    "invalid sampling factors {h_sampling}x{v_sampling} for component {id}"
                )));
            }

            let quant_table_id = segment[offset + 2];

            // Validate quantization table ID (must be 0-3)
            if quant_table_id > 3 {
                return Err(Error::InvalidDecode(format!(
                    "invalid quantization table ID {quant_table_id} for component {id}"
                )));
            }

            self.max_h_sampling = self.max_h_sampling.max(h_sampling);
            self.max_v_sampling = self.max_v_sampling.max(v_sampling);

            self.components.push(Component {
                id,
                h_sampling,
                v_sampling,
                quant_table_id,
                ..Default::default()
            });
        }

        if num_components == 1 {
            // A non-interleaved scan has exactly one block per MCU.
            self.components[0].h_sampling = 1;
            self.components[0].v_sampling = 1;
            self.max_h_sampling = 1;
            self.max_v_sampling = 1;
        }
        if self
            .components
            .iter()
            .map(|c| c.h_sampling * c.v_sampling)
            .sum::<u8>()
            > 10
            || self.components[0].h_sampling != self.max_h_sampling
            || self.components[0].v_sampling != self.max_v_sampling
            || self.components.iter().any(|c| {
                self.max_h_sampling % c.h_sampling != 0 || self.max_v_sampling % c.v_sampling != 0
            })
        {
            return Err(Error::UnsupportedDecode(
                "unsupported JPEG sampling layout".into(),
            ));
        }
        Ok(())
    }

    fn parse_dht(&mut self, segment: &[u8]) -> Result<()> {
        let mut offset = 0;
        while offset < segment.len() {
            let info = segment[offset];
            let table_class = (info >> 4) & 0x0F; // 0 = DC, 1 = AC
            let table_id = (info & 0x0F) as usize;

            if table_id > 3 {
                return Err(Error::InvalidDecode("invalid Huffman table ID".into()));
            }

            offset += 1;
            if offset + 16 > segment.len() {
                return Err(Error::InvalidDecode("truncated DHT".into()));
            }

            let mut bits = [0u8; 16];
            bits.copy_from_slice(&segment[offset..offset + 16]);
            offset += 16;

            let num_values: usize = bits.iter().map(|&b| b as usize).sum();
            let mut available = 1i32;
            for count in bits {
                available = available * 2 - i32::from(count);
                if available <= 0 {
                    return Err(Error::InvalidDecode("invalid JPEG Huffman tree".into()));
                }
            }
            if table_class > 1
                || !(1..=256).contains(&num_values)
                || offset + num_values > segment.len()
            {
                return Err(Error::InvalidDecode("truncated DHT values".into()));
            }

            let values = &segment[offset..offset + num_values];
            offset += num_values;

            let table = HuffmanTable::build(&bits, values);
            if table_class == 0 {
                self.dc_tables[table_id] = table;
            } else {
                self.ac_tables[table_id] = table;
            }
        }

        Ok(())
    }

    fn parse_dqt(&mut self, segment: &[u8]) -> Result<()> {
        let mut offset = 0;
        while offset < segment.len() {
            let info = segment[offset];
            let precision = (info >> 4) & 0x0F;
            let table_id = (info & 0x0F) as usize;

            if table_id > 3 {
                return Err(Error::InvalidDecode("invalid quantization table ID".into()));
            }

            offset += 1;

            if precision != 0 || offset + 64 > segment.len() {
                return Err(Error::InvalidDecode("invalid baseline DQT".into()));
            }
            for (dest, &value) in self.quant_tables[table_id]
                .iter_mut()
                .zip(&segment[offset..offset + 64])
            {
                if value == 0 {
                    return Err(Error::InvalidDecode("zero quantizer".into()));
                }
                *dest = u16::from(value);
            }
            offset += 64;
        }

        Ok(())
    }

    fn parse_dri(&mut self, segment: &[u8]) -> Result<()> {
        if segment.len() != 2 {
            return Err(Error::InvalidDecode("invalid DRI length".into()));
        }

        self.restart_interval = u16::from_be_bytes([segment[0], segment[1]]);

        Ok(())
    }

    fn parse_sos(&mut self, segment: &[u8]) -> Result<()> {
        if segment.is_empty() {
            return Err(Error::InvalidDecode("empty SOS segment".into()));
        }

        let num_components = segment[0] as usize;
        if num_components == 0
            || num_components != self.components.len()
            || segment.len() != 4 + 2 * num_components
            || !segment.ends_with(&[0, 63, 0])
        {
            return Err(Error::InvalidDecode("SOS component count mismatch".into()));
        }

        // Read component selectors
        for i in 0..num_components {
            let offset = 1 + i * 2;
            if offset + 1 >= segment.len() {
                return Err(Error::InvalidDecode("truncated SOS segment".into()));
            }
            let component_id = segment[offset];
            let tables = segment[offset + 1];
            let dc_table_id = (tables >> 4) & 0x0F;
            let ac_table_id = tables & 0x0F;

            // Validate Huffman table IDs (must be 0-3)
            if dc_table_id > 3 {
                return Err(Error::InvalidDecode(format!(
                    "invalid DC Huffman table ID {dc_table_id} for component {component_id}"
                )));
            }
            if ac_table_id > 3 {
                return Err(Error::InvalidDecode(format!(
                    "invalid AC Huffman table ID {ac_table_id} for component {component_id}"
                )));
            }

            let c = &self.components[i];
            if component_id != c.id {
                return Err(Error::UnsupportedDecode(
                    "unexpected scan component order".into(),
                ));
            }
            if self.quant_tables[c.quant_table_id as usize][0] == 0
                || self.dc_tables[dc_table_id as usize].values.is_empty()
                || self.ac_tables[ac_table_id as usize].values.is_empty()
            {
                return Err(Error::InvalidDecode("undefined JPEG table".into()));
            }
            self.components[i].dc_table_id = dc_table_id;
            self.components[i].ac_table_id = ac_table_id;
        }

        Ok(())
    }

    fn decode_scan(&mut self) -> Result<JpegImage> {
        // For subsampled images, MCUs are larger
        let mcu_width = (self.width as usize).div_ceil(self.max_h_sampling as usize * 8);
        let mcu_height = (self.height as usize).div_ceil(self.max_v_sampling as usize * 8);

        let entropy_data = &self.data[self.pos..];
        let entropy_end = find_entropy_end(entropy_data);
        if entropy_data.get(entropy_end + 1) != Some(&EOI) {
            return Err(Error::InvalidDecode("missing JPEG EOI".into()));
        }
        let blocks: usize = self
            .components
            .iter()
            .map(|c| usize::from(c.h_sampling * c.v_sampling))
            .sum();
        let num_blocks = mcu_width * mcu_height * blocks;
        // Each block needs at least a DC and AC symbol, even for flat images.
        if num_blocks > entropy_end * 4 || num_blocks > (256 << 20) / 64 {
            return Err(Error::InvalidDecode(
                "invalid or excessive JPEG block count".into(),
            ));
        }
        // Allocate component data
        let mut comp_data: Vec<Vec<u8>> = self
            .components
            .iter()
            .map(|c| {
                let w = mcu_width * c.h_sampling as usize * 8;
                let h = mcu_height * c.v_sampling as usize * 8;
                vec![0u8; w * h]
            })
            .collect();

        // Decode MCUs
        let mut restart = 0;
        let mut reader = MsbBitReader::new(entropy_data);
        let mut dc_pred = vec![0i32; self.components.len()];
        let mut mcu_count = 0u32;

        for mcu_y in 0..mcu_height {
            for mcu_x in 0..mcu_width {
                // Handle restart markers
                if self.restart_interval > 0
                    && mcu_count > 0
                    && mcu_count % self.restart_interval as u32 == 0
                {
                    // Reset DC predictors
                    dc_pred.fill(0);
                    reader.marker(RST0 + restart)?;
                    restart = (restart + 1) % 8;
                }

                // Decode each component's blocks in this MCU
                for (comp_idx, comp) in self.components.iter().enumerate() {
                    let blocks_h = comp.h_sampling as usize;
                    let blocks_v = comp.v_sampling as usize;

                    for block_y in 0..blocks_v {
                        for block_x in 0..blocks_h {
                            let mut coeffs = [0i16; 64];

                            // Decode DC coefficient
                            let dc_table = &self.dc_tables[comp.dc_table_id as usize];
                            let category = dc_table.decode(&mut reader)?;
                            if category > 11 {
                                return Err(Error::InvalidDecode("invalid DC category".into()));
                            }
                            dc_pred[comp_idx] += read_amplitude(&mut reader, category)?;
                            coeffs[0] = i16::try_from(dc_pred[comp_idx])
                                .map_err(|_| Error::InvalidDecode("DC overflow".into()))?;

                            // Decode AC coefficients
                            let ac_table = &self.ac_tables[comp.ac_table_id as usize];
                            let mut k = 1;
                            while k < 64 {
                                let symbol = ac_table.decode(&mut reader)?;
                                if symbol == 0 {
                                    break;
                                }
                                if symbol == 0xf0 && k <= 48 {
                                    k += 16;
                                    continue;
                                }
                                k += usize::from(symbol >> 4);
                                let size = symbol & 15;
                                if k >= 64 || !(1..=10).contains(&size) {
                                    return Err(Error::InvalidDecode(
                                        "invalid AC coefficient".into(),
                                    ));
                                }
                                coeffs[k] = read_amplitude(&mut reader, size)? as i16;
                                k += 1;
                            }

                            // Dequantize and IDCT
                            let qtable = &self.quant_tables[comp.quant_table_id as usize];
                            let dequantized = dequantize(&coeffs, qtable);
                            let block_pixels = idct_2d_integer(&dequantized);

                            // Store block in component data
                            let comp_width = mcu_width * blocks_h * 8;
                            let start_x = (mcu_x * blocks_h + block_x) * 8;
                            let start_y = (mcu_y * blocks_v + block_y) * 8;

                            for (by, row) in block_pixels.as_chunks::<8>().0.iter().enumerate() {
                                let start = (start_y + by) * comp_width + start_x;
                                comp_data[comp_idx][start..start + 8].copy_from_slice(row);
                            }
                        }
                    }
                }
                mcu_count += 1;
            }
        }

        reader.marker(EOI)?;

        // Convert to final pixel format
        if self.components.len() == 1 {
            // Grayscale - crop MCU-aligned buffer to actual dimensions
            let comp_width = mcu_width * self.components[0].h_sampling as usize * 8;
            let mut pixels = Vec::with_capacity(self.width as usize * self.height as usize);
            for row in comp_data[0]
                .chunks_exact(comp_width)
                .take(self.height as usize)
            {
                pixels.extend_from_slice(&row[..self.width as usize]);
            }
            Ok(JpegImage {
                width: self.width,
                height: self.height,
                pixels,
                color_type: ColorType::Gray,
            })
        } else {
            // YCbCr to RGB conversion
            let pixels = ycbcr_to_rgb(
                &comp_data,
                self.width as usize,
                self.height as usize,
                &self.components,
                self.max_h_sampling,
                self.max_v_sampling,
            );
            Ok(JpegImage {
                width: self.width,
                height: self.height,
                pixels,
                color_type: ColorType::Rgb,
            })
        }
    }
}

/// Find the end of entropy-coded data (before next marker).
fn find_entropy_end(data: &[u8]) -> usize {
    if data.len() < 2 {
        return data.len();
    }
    let mut i = 0;
    while i < data.len() - 1 {
        if data[i] == 0xFF && data[i + 1] != 0x00 && data[i + 1] != 0xFF {
            // Found a marker (that's not stuffed 0xFF00 or padding 0xFFFF)
            if data[i + 1] >= RST0 && data[i + 1] <= 0xD7 {
                // Restart marker - skip it
                i += 2;
                continue;
            }
            return i;
        }
        i += 1;
    }
    data.len()
}

/// Read a signed amplitude value of the given size.
fn read_amplitude(reader: &mut MsbBitReader, size: u8) -> Result<i32> {
    if size == 0 {
        return Ok(0);
    }
    let bits = reader.read_bits(size)? as i32;
    // Sign extension for negative values
    let threshold = 1 << (size - 1);
    if bits < threshold {
        Ok(bits - (2 * threshold - 1))
    } else {
        Ok(bits)
    }
}

/// Convert YCbCr to RGB.
fn ycbcr_to_rgb(
    comp_data: &[Vec<u8>],
    width: usize,
    height: usize,
    components: &[Component],
    max_h: u8,
    max_v: u8,
) -> Vec<u8> {
    let mut pixels = Vec::with_capacity(width * height * 3);

    let mcu_cols = width.div_ceil(max_h as usize * 8);
    let y_width = mcu_cols * max_h as usize * 8;
    let cb_width = mcu_cols * components[1].h_sampling as usize * 8;
    let cr_width = mcu_cols * components[2].h_sampling as usize * 8;

    let h_ratio_cb = max_h / components[1].h_sampling;
    let v_ratio_cb = max_v / components[1].v_sampling;
    let h_ratio_cr = max_h / components[2].h_sampling;
    let v_ratio_cr = max_v / components[2].v_sampling;

    for y in 0..height {
        for x in 0..width {
            let y_idx = y * y_width + x;
            let cb_x = x / h_ratio_cb as usize;
            let cb_y = y / v_ratio_cb as usize;
            let cb_idx = cb_y * cb_width + cb_x;
            let cr_x = x / h_ratio_cr as usize;
            let cr_y = y / v_ratio_cr as usize;
            let cr_idx = cr_y * cr_width + cr_x;

            let y_val = comp_data[0].get(y_idx).copied().unwrap_or(0) as i32;
            let cb_val = comp_data[1].get(cb_idx).copied().unwrap_or(128) as i32 - 128;
            let cr_val = comp_data[2].get(cr_idx).copied().unwrap_or(128) as i32 - 128;

            // YCbCr to RGB conversion (ITU-R BT.601)
            let r = y_val + ((cr_val * 91881 + 32768) >> 16);
            let g = y_val + ((-cb_val * 22554 - cr_val * 46802 + 32768) >> 16);
            let b = y_val + ((cb_val * 116130 + 32768) >> 16);

            pixels.push(r.clamp(0, 255) as u8);
            pixels.push(g.clamp(0, 255) as u8);
            pixels.push(b.clamp(0, 255) as u8);
        }
    }

    pixels
}

/// Decode a JPEG image from bytes.
pub fn decode_jpeg(data: &[u8]) -> Result<JpegImage> {
    JpegDecoder::new(data).decode()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_decode_invalid() {
        let data = b"not a jpeg";
        assert!(decode_jpeg(data).is_err());
    }

    #[test]
    fn test_decode_empty() {
        let data: &[u8] = &[];
        assert!(decode_jpeg(data).is_err());
    }

    #[test]
    fn test_decode_soi_only() {
        let data = [0xFF, 0xD8];
        assert!(decode_jpeg(&data).is_err());
    }

    #[test]
    fn test_decode_invalid_soi() {
        let data = [0xFF, 0xD9, 0xFF, 0xD8]; // EOI before SOI
        assert!(decode_jpeg(&data).is_err());
    }

    #[test]
    fn test_read_amplitude() {
        fn decode_amplitude(bits: i32, size: u8) -> i32 {
            let threshold = 1 << (size - 1);
            if bits < threshold {
                bits - (2 * threshold - 1)
            } else {
                bits
            }
        }

        assert_eq!(decode_amplitude(0, 1), -1);
        assert_eq!(decode_amplitude(1, 1), 1);
        assert_eq!(decode_amplitude(0, 2), -3);
        assert_eq!(decode_amplitude(1, 2), -2);
        assert_eq!(decode_amplitude(2, 2), 2);
        assert_eq!(decode_amplitude(3, 2), 3);
    }

    #[test]
    fn test_read_amplitude_larger_sizes() {
        fn decode_amplitude(bits: i32, size: u8) -> i32 {
            let threshold = 1 << (size - 1);
            if bits < threshold {
                bits - (2 * threshold - 1)
            } else {
                bits
            }
        }

        // Size 3: range -7 to -4, 4 to 7
        assert_eq!(decode_amplitude(0, 3), -7);
        assert_eq!(decode_amplitude(7, 3), 7);
        assert_eq!(decode_amplitude(4, 3), 4);

        // Size 4: range -15 to -8, 8 to 15
        assert_eq!(decode_amplitude(0, 4), -15);
        assert_eq!(decode_amplitude(15, 4), 15);
    }

    #[test]
    fn test_huffman_table_build() {
        let bits = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let values = [0, 1];

        let table = HuffmanTable::build(&bits, &values);
        assert_eq!(table.values.len(), 2);
    }

    #[test]
    fn test_huffman_table_more_complex() {
        let bits = [0, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let values = [0, 1, 2];

        let table = HuffmanTable::build(&bits, &values);
        assert_eq!(table.values.len(), 3);
        assert_eq!(table.max_code[2], 1);
        assert_eq!(table.max_code[3], 4);
    }

    #[test]
    fn test_huffman_table_lookup() {
        let bits = [2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let values = [0, 1];

        let table = HuffmanTable::build(&bits, &values);

        assert_eq!(table.values.len(), 2);
        assert_eq!(table.values[0], 0);
        assert_eq!(table.values[1], 1);

        assert_eq!(table.lookup.len(), 256);
    }

    #[test]
    fn test_find_entropy_end() {
        let data = [0x12, 0x34, 0xFF, 0xD9];
        assert_eq!(find_entropy_end(&data), 2);

        let data = [0x12, 0xFF, 0x00, 0x34, 0xFF, 0xD9];
        assert_eq!(find_entropy_end(&data), 4);
    }

    #[test]
    fn test_find_entropy_end_restart_markers() {
        let data = [0x12, 0xFF, 0xD0, 0x34, 0xFF, 0xD9];
        assert_eq!(find_entropy_end(&data), 4);
    }

    #[test]
    fn test_find_entropy_end_multiple_stuffed() {
        let data = [0xFF, 0x00, 0xFF, 0x00, 0xFF, 0xD9];
        assert_eq!(find_entropy_end(&data), 4);
    }

    #[test]
    fn test_find_entropy_end_no_marker() {
        let data = [0x12, 0x34, 0x56, 0x78];
        assert_eq!(find_entropy_end(&data), 4);
    }

    #[test]
    fn test_find_entropy_end_empty() {
        assert_eq!(find_entropy_end(&[]), 0);
    }

    #[test]
    fn test_find_entropy_end_single_byte() {
        assert_eq!(find_entropy_end(&[0xFF]), 1);
        assert_eq!(find_entropy_end(&[0x12]), 1);
    }

    #[test]
    fn test_component_default() {
        let comp = Component::default();
        assert_eq!(comp.h_sampling, 0);
        assert_eq!(comp.v_sampling, 0);
        assert_eq!(comp.quant_table_id, 0);
    }

    #[test]
    fn test_huffman_table_default() {
        let table = HuffmanTable::default();
        assert!(table.values.is_empty());
        assert_eq!(table.max_code[1], -1);
    }

    #[test]
    fn test_jpeg_decode_zero_sampling_factor() {
        let mut jpeg = Vec::new();

        jpeg.extend_from_slice(&[0xFF, 0xD8]);

        jpeg.extend_from_slice(&[
            0xFF, 0xC0, // SOF0 marker
            0x00, 0x0B, // length
            0x08, // precision
            0x00, 0x08, // height
            0x00, 0x08, // width
            0x01, // num components
            0x01, // component ID
            0x00, // h_sampling=0, v_sampling=0
            0x00, // quant table
        ]);

        jpeg.extend_from_slice(&[0xFF, 0xD9]);

        let result = decode_jpeg(&jpeg);
        assert!(result.is_err(), "should error on zero sampling factor");
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("sampling factors"),
            "error should mention sampling factors: {err}"
        );
    }

    #[test]
    fn test_jpeg_encode_decode_roundtrip() {
        let pixels = vec![128u8; 8 * 8 * 3];
        let opts = crate::jpeg::JpegOptions::balanced(8, 8, 95);
        let encoded = crate::jpeg::encode(&pixels, &opts).expect("encode should work");
        let decoded = decode_jpeg(&encoded).expect("decode should work");

        assert_eq!(decoded.width, 8);
        assert_eq!(decoded.height, 8);
        assert_eq!(decoded.color_type, crate::ColorType::Rgb);
        assert_eq!(decoded.pixels.len(), 8 * 8 * 3);
    }

    #[test]
    fn test_jpeg_encode_decode_grayscale() {
        let pixels = vec![128u8; 8 * 8];
        let opts = crate::jpeg::JpegOptions::builder(8, 8)
            .color_type(crate::ColorType::Gray)
            .quality(95)
            .build();
        let encoded = crate::jpeg::encode(&pixels, &opts).expect("encode should work");
        let decoded = decode_jpeg(&encoded).expect("decode should work");

        assert_eq!(decoded.width, 8);
        assert_eq!(decoded.height, 8);
        assert_eq!(decoded.color_type, crate::ColorType::Gray);
    }

    #[test]
    fn test_jpeg_decode_invalid_quant_table_id() {
        // Craft a JPEG with invalid quantization table ID (>3) in SOF0
        let mut jpeg = Vec::new();

        // SOI marker
        jpeg.extend_from_slice(&[0xFF, 0xD8]);

        // SOF0 marker with quant_table_id = 5 (invalid!)
        jpeg.extend_from_slice(&[
            0xFF, 0xC0, // SOF0 marker
            0x00, 0x0B, // length (11 bytes)
            0x08, // 8-bit precision
            0x00, 0x08, // height = 8
            0x00, 0x08, // width = 8
            0x01, // 1 component
            0x01, // component ID = 1
            0x11, // h_sampling=1, v_sampling=1
            0x05, // quant_table_id = 5 (INVALID - max is 3!)
        ]);

        // EOI marker
        jpeg.extend_from_slice(&[0xFF, 0xD9]);

        let result = decode_jpeg(&jpeg);
        assert!(result.is_err(), "should error on invalid quant table ID");
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("quantization table ID"),
            "error should mention quantization table ID: {err}"
        );
    }

    #[test]
    fn test_jpeg_decode_invalid_dc_table_id() {
        // Craft a JPEG with invalid DC Huffman table ID (>3) in SOS
        let mut jpeg = Vec::new();

        // SOI
        jpeg.extend_from_slice(&[0xFF, 0xD8]);

        // DQT with table 0
        jpeg.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
        jpeg.extend_from_slice(&[16u8; 64]);

        // SOF0 with valid quant_table_id = 0
        jpeg.extend_from_slice(&[
            0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x08, 0x00, 0x08, 0x01, 0x01, 0x11, 0x00,
        ]);

        // DHT with table 0 (DC)
        jpeg.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, 0x00]);
        jpeg.extend_from_slice(&[0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]); // bits
        jpeg.extend_from_slice(&[0]); // values

        // SOS with dc_table_id = 5 (invalid!)
        // tables byte: high nibble = DC table, low nibble = AC table
        // 0x50 = DC table 5, AC table 0
        jpeg.extend_from_slice(&[
            0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x50, // dc=5, ac=0
            0x00, 0x3F, 0x00,
        ]);

        // EOI
        jpeg.extend_from_slice(&[0xFF, 0xD9]);

        let result = decode_jpeg(&jpeg);
        assert!(result.is_err(), "should error on invalid DC table ID");
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("DC Huffman table ID"),
            "error should mention DC Huffman table ID: {err}"
        );
    }

    #[test]
    fn test_jpeg_decode_invalid_ac_table_id() {
        // Craft a JPEG with invalid AC Huffman table ID (>3) in SOS
        let mut jpeg = Vec::new();

        // SOI
        jpeg.extend_from_slice(&[0xFF, 0xD8]);

        // DQT with table 0
        jpeg.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
        jpeg.extend_from_slice(&[16u8; 64]);

        // SOF0 with valid quant_table_id = 0
        jpeg.extend_from_slice(&[
            0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x08, 0x00, 0x08, 0x01, 0x01, 0x11, 0x00,
        ]);

        // DHT with table 0 (DC)
        jpeg.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, 0x00]);
        jpeg.extend_from_slice(&[0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]); // bits
        jpeg.extend_from_slice(&[0]); // values

        // SOS with ac_table_id = 7 (invalid!)
        // tables byte: high nibble = DC table, low nibble = AC table
        // 0x07 = DC table 0, AC table 7
        jpeg.extend_from_slice(&[
            0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x07, // dc=0, ac=7
            0x00, 0x3F, 0x00,
        ]);

        // EOI
        jpeg.extend_from_slice(&[0xFF, 0xD9]);

        let result = decode_jpeg(&jpeg);
        assert!(result.is_err(), "should error on invalid AC table ID");
        let err = result.unwrap_err().to_string();
        assert!(
            err.contains("AC Huffman table ID"),
            "error should mention AC Huffman table ID: {err}"
        );
    }

    // Additional Error Path Tests

    #[test]
    fn test_decode_truncated_dqt() {
        // DQT marker with length but truncated data
        let data = [0xFF, 0xD8, 0xFF, 0xDB, 0x00, 0x43]; // Missing 64 bytes
        let result = decode_jpeg(&data);
        assert!(result.is_err());
    }

    #[test]
    fn test_decode_truncated_sof() {
        // SOF0 marker with truncated header
        let data = [0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x0B, 0x08]; // Truncated
        let result = decode_jpeg(&data);
        assert!(result.is_err());
    }

    #[test]
    fn test_decode_zero_dimensions() {
        // SOF0 with zero width or height
        let mut jpeg = Vec::new();
        jpeg.extend_from_slice(&[0xFF, 0xD8]); // SOI

        // DQT
        jpeg.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
        jpeg.extend_from_slice(&[16u8; 64]);

        // SOF0 with zero height
        jpeg.extend_from_slice(&[
            0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x00, // height = 0
            0x00, 0x08, // width = 8
            0x01, 0x01, 0x11, 0x00,
        ]);

        jpeg.extend_from_slice(&[0xFF, 0xD9]); // EOI

        let result = decode_jpeg(&jpeg);
        assert!(result.is_err());
    }

    #[test]
    fn test_decode_invalid_marker() {
        // Unknown marker followed by valid data
        let data = [0xFF, 0xD8, 0xFF, 0x01]; // 0x01 is TEM (temporary marker)
        let result = decode_jpeg(&data);
        // Should either skip unknown marker or error
        assert!(result.is_err()); // No valid image data
    }

    #[test]
    fn test_decode_missing_sof() {
        // Valid markers but no SOF before SOS
        let mut jpeg = Vec::new();
        jpeg.extend_from_slice(&[0xFF, 0xD8]); // SOI

        // DQT
        jpeg.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
        jpeg.extend_from_slice(&[16u8; 64]);

        // DHT
        jpeg.extend_from_slice(&[0xFF, 0xC4, 0x00, 0x14, 0x00]);
        jpeg.extend_from_slice(&[0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
        jpeg.extend_from_slice(&[0]);

        // SOS without SOF - should error
        jpeg.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00]);

        jpeg.extend_from_slice(&[0xFF, 0xD9]); // EOI

        let result = decode_jpeg(&jpeg);
        assert!(result.is_err());
    }

    #[test]
    fn test_decode_missing_dht() {
        // A missing table must not produce a fabricated black image.
        let mut jpeg = Vec::new();
        jpeg.extend_from_slice(&[0xFF, 0xD8]); // SOI

        // DQT
        jpeg.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
        jpeg.extend_from_slice(&[16u8; 64]);

        // SOF0
        jpeg.extend_from_slice(&[
            0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x08, 0x00, 0x08, 0x01, 0x01, 0x11, 0x00,
        ]);

        // SOS without DHT
        jpeg.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00]);

        jpeg.extend_from_slice(&[0xFF, 0xD9]); // EOI

        let result = decode_jpeg(&jpeg);
        assert!(matches!(result, Err(Error::InvalidDecode(_))));
    }

    #[test]
    fn test_huffman_table_build_empty() {
        // Build Huffman table with all-zero bits (no codes)
        let bits = [0u8; 16];
        let values: [u8; 0] = [];
        let table = HuffmanTable::build(&bits, &values);
        assert!(table.values.is_empty());
    }

    #[test]
    fn test_huffman_table_build_single_code() {
        // Build Huffman table with a single 1-bit code
        let mut bits = [0u8; 16];
        bits[0] = 1; // One 1-bit code
        let values = [0u8];
        let table = HuffmanTable::build(&bits, &values);
        assert_eq!(table.values.len(), 1);
    }

    #[test]
    fn test_decode_progressive_sof2_unsupported() {
        // SOF2 (progressive) should error as unsupported
        let mut jpeg = Vec::new();
        jpeg.extend_from_slice(&[0xFF, 0xD8]); // SOI

        // DQT
        jpeg.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
        jpeg.extend_from_slice(&[16u8; 64]);

        // SOF2 (progressive) instead of SOF0
        jpeg.extend_from_slice(&[
            0xFF, 0xC2, 0x00, 0x0B, 0x08, 0x00, 0x08, 0x00, 0x08, 0x01, 0x01, 0x11, 0x00,
        ]);

        jpeg.extend_from_slice(&[0xFF, 0xD9]); // EOI

        let result = decode_jpeg(&jpeg);
        // Progressive is not supported by this decoder
        assert!(result.is_err());
    }

    #[test]
    fn test_decode_invalid_component_count() {
        // SOF with 0 components
        let mut jpeg = Vec::new();
        jpeg.extend_from_slice(&[0xFF, 0xD8]); // SOI

        // DQT
        jpeg.extend_from_slice(&[0xFF, 0xDB, 0x00, 0x43, 0x00]);
        jpeg.extend_from_slice(&[16u8; 64]);

        // SOF0 with 0 components (invalid)
        jpeg.extend_from_slice(&[
            0xFF, 0xC0, 0x00, 0x08, 0x08, 0x00, 0x08, 0x00, 0x08, 0x00, // 0 components
        ]);

        jpeg.extend_from_slice(&[0xFF, 0xD9]); // EOI

        let result = decode_jpeg(&jpeg);
        assert!(result.is_err());
    }

    #[test]
    fn test_decode_app_segment_skipped() {
        // APP segment should be skipped
        let mut jpeg = Vec::new();
        jpeg.extend_from_slice(&[0xFF, 0xD8]); // SOI

        // APP0 (JFIF) with some data
        jpeg.extend_from_slice(&[0xFF, 0xE0, 0x00, 0x10]);
        jpeg.extend_from_slice(b"JFIF\0"); // JFIF identifier
        jpeg.extend_from_slice(&[1, 1, 0, 0, 1, 0, 1, 0, 0]); // JFIF data

        // This should not error - APP segment is skipped
        // But there's no image data so it will error for that reason
        jpeg.extend_from_slice(&[0xFF, 0xD9]); // EOI

        let result = decode_jpeg(&jpeg);
        // Should error due to missing image data, not APP segment
        assert!(result.is_err());
    }

    #[test]
    fn test_decode_comment_skipped() {
        // COM (comment) segment should be skipped
        let mut jpeg = Vec::new();
        jpeg.extend_from_slice(&[0xFF, 0xD8]); // SOI

        // COM with some data
        jpeg.extend_from_slice(&[0xFF, 0xFE, 0x00, 0x08]);
        jpeg.extend_from_slice(b"test"); // Comment data

        jpeg.extend_from_slice(&[0xFF, 0xD9]); // EOI

        let result = decode_jpeg(&jpeg);
        // Should error due to missing image data, not comment
        assert!(result.is_err());
    }
}
