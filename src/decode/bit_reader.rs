//! Bit-level reader for DEFLATE and JPEG decoding.
//!
//! Provides efficient bit reading with peek/consume semantics for Huffman decoding.

use crate::error::{Error, Result};

/// Bit reader for LSB-first bit streams (DEFLATE).
///
/// Maintains a bit buffer filled from the input byte stream.
pub struct BitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u64,
    bits_in_buf: u8,
}

impl<'a> BitReader<'a> {
    /// Create a new bit reader from a byte slice.
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            bit_buf: 0,
            bits_in_buf: 0,
        }
    }

    /// Ensure at least `n` bits are available in the buffer.
    #[inline]
    fn ensure(&mut self, n: u8) -> Result<()> {
        while self.bits_in_buf < n {
            if self.pos >= self.data.len() {
                return Err(Error::InvalidDecode("unexpected end of stream".into()));
            }
            self.bit_buf |= (self.data[self.pos] as u64) << self.bits_in_buf;
            self.pos += 1;
            self.bits_in_buf += 8;
        }
        Ok(())
    }

    /// Peek at the next `n` bits without consuming them (LSB-first).
    #[inline]
    pub fn peek_bits(&mut self, n: u8) -> Result<u32> {
        debug_assert!(n <= 32);
        self.ensure(n)?;
        Ok((self.bit_buf & ((1u64 << n) - 1)) as u32)
    }

    /// Try to peek at `n` bits, returning available bits and count if stream ends.
    /// Returns Ok((bits, actual_count)) where actual_count <= n.
    /// This is useful for Huffman decoding near end of stream.
    #[inline]
    pub fn try_peek_bits(&mut self, n: u8) -> Result<(u32, u8)> {
        debug_assert!(n <= 32);
        // A single unaligned word refill fits whenever n <= 32 and we
        // need more bits. Near EOF only consume bytes that actually exist.
        if self.bits_in_buf < n {
            if let Some(word) = self.data[self.pos..].first_chunk::<4>() {
                self.bit_buf |= u64::from(u32::from_le_bytes(*word)) << self.bits_in_buf;
                self.pos += 4;
                self.bits_in_buf += 32;
            }
        }
        while self.bits_in_buf < n && self.pos < self.data.len() {
            self.bit_buf |= (self.data[self.pos] as u64) << self.bits_in_buf;
            self.pos += 1;
            self.bits_in_buf += 8;
        }
        let actual = self.bits_in_buf.min(n);
        Ok(((self.bit_buf & ((1u64 << actual) - 1)) as u32, actual))
    }

    /// Consume `n` bits from the buffer.
    #[inline]
    pub fn consume(&mut self, n: u8) {
        debug_assert!(n <= self.bits_in_buf);
        self.bit_buf >>= n;
        self.bits_in_buf -= n;
    }

    /// Read `n` bits LSB-first (for DEFLATE).
    #[inline]
    pub fn read_bits(&mut self, n: u8) -> Result<u32> {
        let val = self.peek_bits(n)?;
        self.consume(n);
        Ok(val)
    }

    /// Align to byte boundary (discard remaining bits in current byte).
    pub fn align_to_byte(&mut self) {
        let discard = self.bits_in_buf % 8;
        if discard > 0 {
            self.bit_buf >>= discard;
            self.bits_in_buf -= discard;
        }
    }

    /// Read a byte directly (after aligning).
    #[allow(dead_code)]
    pub fn read_byte(&mut self) -> Result<u8> {
        self.read_bits(8).map(|v| v as u8)
    }

    /// Read bytes directly into a buffer (assumes byte-aligned).
    pub fn read_bytes(&mut self, buf: &mut [u8]) -> Result<()> {
        // First drain any buffered bits
        let buffered_bytes = (self.bits_in_buf / 8) as usize;
        let from_buf = buffered_bytes.min(buf.len());
        for byte in buf.iter_mut().take(from_buf) {
            *byte = (self.bit_buf & 0xFF) as u8;
            self.bit_buf >>= 8;
            self.bits_in_buf -= 8;
        }

        // Read remaining directly from input
        let remaining = &mut buf[from_buf..];
        if self.pos + remaining.len() > self.data.len() {
            return Err(Error::InvalidDecode("unexpected end of stream".into()));
        }
        remaining.copy_from_slice(&self.data[self.pos..self.pos + remaining.len()]);
        self.pos += remaining.len();
        Ok(())
    }

    /// Check if we've reached the end of the stream.
    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.pos >= self.data.len() && self.bits_in_buf == 0
    }

    /// Get current byte position (for debugging).
    #[allow(dead_code)]
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Get remaining bytes in stream.
    #[allow(dead_code)]
    pub fn remaining_bytes(&self) -> usize {
        self.data.len() - self.pos + (self.bits_in_buf as usize / 8)
    }
}

/// Bit reader for MSB-first bit streams (JPEG).
///
/// JPEG uses MSB-first bit ordering and has special byte-stuffing rules
/// where 0xFF bytes are followed by 0x00 which must be skipped.
pub struct MsbBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    bit_buf: u32,
    bits_in_buf: u8,
}

impl<'a> MsbBitReader<'a> {
    /// Create a new MSB-first bit reader.
    pub fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            bit_buf: 0,
            bits_in_buf: 0,
        }
    }

    /// Read the next byte, handling JPEG byte stuffing.
    fn next_byte(&mut self) -> Result<u8> {
        if self.pos >= self.data.len() {
            return Err(Error::InvalidDecode("unexpected end of JPEG data".into()));
        }
        let byte = self.data[self.pos];
        self.pos += 1;

        // Handle JPEG byte stuffing: 0xFF 0x00 -> 0xFF
        if byte == 0xFF {
            if self.pos >= self.data.len() {
                return Err(Error::InvalidDecode("unexpected end after 0xFF".into()));
            }
            let next = self.data[self.pos];
            if next == 0x00 {
                // Stuffed byte, consume the 0x00
                self.pos += 1;
            } else {
                // Other marker - indicates end of entropy-coded data
                // Back up so caller can see the marker
                self.pos -= 1;
                return Err(Error::InvalidDecode("marker in entropy data".into()));
            }
        }
        Ok(byte)
    }

    /// A lookahead must never consume the next interval's marker. Only
    /// discard padding when the caller reaches an actual MCU boundary.
    pub fn marker(&mut self, expected: u8) -> Result<()> {
        if self.bits_in_buf >= 8 || self.data.get(self.pos) != Some(&0xff) {
            return Err(Error::InvalidDecode("missing JPEG marker".into()));
        }
        while self.data.get(self.pos) == Some(&0xff) {
            self.pos += 1;
        }
        if self.data.get(self.pos) != Some(&expected) {
            return Err(Error::InvalidDecode("unexpected JPEG marker".into()));
        }
        self.pos += 1;
        self.bits_in_buf = 0;
        self.bit_buf = 0;
        Ok(())
    }

    /// Ensure at least `n` bits are available in the buffer.
    #[inline]
    fn ensure(&mut self, n: u8) -> Result<()> {
        while self.bits_in_buf < n {
            let byte = self.next_byte()?;
            // MSB-first: new byte goes to the left
            self.bit_buf = (self.bit_buf << 8) | (byte as u32);
            self.bits_in_buf += 8;
        }
        Ok(())
    }

    /// Peek at the next `n` bits without consuming them (MSB-first).
    #[inline]
    pub fn peek_bits(&mut self, n: u8) -> Result<u32> {
        debug_assert!(n <= 25); // Limited by buffer size minus overhead
        self.ensure(n)?;
        // Extract top n bits
        Ok((self.bit_buf >> (self.bits_in_buf - n)) & ((1 << n) - 1))
    }

    /// Consume `n` bits from the buffer.
    #[inline]
    pub fn consume(&mut self, n: u8) {
        debug_assert!(n <= self.bits_in_buf);
        self.bits_in_buf -= n;
        // Clear consumed bits (use checked_shl to avoid overflow when bits_in_buf is 32)
        self.bit_buf &= 1u32
            .checked_shl(self.bits_in_buf as u32)
            .unwrap_or(0)
            .wrapping_sub(1);
    }

    /// Read `n` bits MSB-first.
    #[inline]
    pub fn read_bits(&mut self, n: u8) -> Result<u32> {
        let val = self.peek_bits(n)?;
        self.consume(n);
        Ok(val)
    }

    /// Get current position in data.
    #[allow(dead_code)]
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Check if we can read more bits.
    #[allow(dead_code)]
    pub fn has_more(&self) -> bool {
        self.pos < self.data.len() || self.bits_in_buf > 0
    }

    /// Skip to a specific position (for restart markers).
    #[allow(dead_code)]
    pub fn seek(&mut self, pos: usize) {
        self.pos = pos;
        self.bit_buf = 0;
        self.bits_in_buf = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bit_reader_basic() {
        let data = [0b10110100, 0b11001010];
        let mut reader = BitReader::new(&data);

        assert_eq!(reader.read_bits(4).unwrap(), 0b0100);
        assert_eq!(reader.read_bits(4).unwrap(), 0b1011);
        assert_eq!(reader.read_bits(8).unwrap(), 0b11001010);
    }

    #[test]
    fn test_bit_reader_peek_consume() {
        let data = [0b10110100];
        let mut reader = BitReader::new(&data);

        assert_eq!(reader.peek_bits(4).unwrap(), 0b0100);
        assert_eq!(reader.peek_bits(4).unwrap(), 0b0100);

        reader.consume(4);
        assert_eq!(reader.peek_bits(4).unwrap(), 0b1011);
    }

    #[test]
    fn test_bit_reader_align() {
        let data = [0xFF, 0xAB];
        let mut reader = BitReader::new(&data);

        reader.read_bits(3).unwrap();
        reader.align_to_byte();
        assert_eq!(reader.read_byte().unwrap(), 0xAB);
    }

    #[test]
    fn test_bit_reader_align_already_aligned() {
        let data = [0xAB, 0xCD];
        let mut reader = BitReader::new(&data);

        reader.read_bits(8).unwrap();
        reader.align_to_byte();
        assert_eq!(reader.read_byte().unwrap(), 0xCD);
    }

    #[test]
    fn test_bit_reader_read_bytes() {
        let data = [0x01, 0x02, 0x03, 0x04];
        let mut reader = BitReader::new(&data);

        let mut buf = [0u8; 4];
        reader.read_bytes(&mut buf).unwrap();
        assert_eq!(buf, [0x01, 0x02, 0x03, 0x04]);
    }

    #[test]
    fn test_bit_reader_read_bytes_partial() {
        let data = [0x01, 0x02, 0x03, 0x04, 0x05];
        let mut reader = BitReader::new(&data);

        let mut buf = [0u8; 3];
        reader.read_bytes(&mut buf).unwrap();
        assert_eq!(buf, [0x01, 0x02, 0x03]);

        let mut buf2 = [0u8; 2];
        reader.read_bytes(&mut buf2).unwrap();
        assert_eq!(buf2, [0x04, 0x05]);
    }

    #[test]
    fn test_bit_reader_eof() {
        let data = [0xFF];
        let mut reader = BitReader::new(&data);

        reader.read_bits(8).unwrap();
        assert!(reader.read_bits(1).is_err());
    }

    #[test]
    fn test_bit_reader_empty() {
        let data: &[u8] = &[];
        let mut reader = BitReader::new(data);

        assert!(reader.read_bits(1).is_err());
        assert!(reader.is_empty());
    }

    #[test]
    fn test_bit_reader_position() {
        let data = [0x01, 0x02, 0x03];
        let mut reader = BitReader::new(&data);

        assert_eq!(reader.position(), 0);
        reader.read_bits(8).unwrap();
        assert_eq!(reader.position(), 1);
    }

    #[test]
    fn test_bit_reader_remaining_bytes() {
        let data = [0x01, 0x02, 0x03, 0x04];
        let mut reader = BitReader::new(&data);

        assert_eq!(reader.remaining_bytes(), 4);
        reader.read_bits(16).unwrap();
        assert_eq!(reader.remaining_bytes(), 2);
    }

    #[test]
    fn test_msb_reader_basic() {
        let data = [0b10110100];
        let mut reader = MsbBitReader::new(&data);

        assert_eq!(reader.read_bits(4).unwrap(), 0b1011);
        assert_eq!(reader.read_bits(4).unwrap(), 0b0100);
    }

    #[test]
    fn test_msb_reader_byte_stuffing() {
        let data = [0xFF, 0x00, 0xAB];
        let mut reader = MsbBitReader::new(&data);

        assert_eq!(reader.read_bits(8).unwrap(), 0xFF);
        assert_eq!(reader.read_bits(8).unwrap(), 0xAB);
    }

    #[test]
    fn test_msb_reader_peek_consume() {
        let data = [0b11001100];
        let mut reader = MsbBitReader::new(&data);

        assert_eq!(reader.peek_bits(4).unwrap(), 0b1100);
        reader.consume(2);
        assert_eq!(reader.peek_bits(4).unwrap(), 0b0011);
    }

    #[test]
    fn test_msb_reader_position() {
        let data = [0x01, 0x02, 0x03];
        let mut reader = MsbBitReader::new(&data);

        assert_eq!(reader.position(), 0);
        reader.read_bits(8).unwrap();
        assert_eq!(reader.position(), 1);
    }

    #[test]
    fn test_msb_reader_has_more() {
        let data = [0xAB];
        let mut reader = MsbBitReader::new(&data);

        assert!(reader.has_more());
        reader.read_bits(8).unwrap();
        assert!(!reader.has_more());
    }

    #[test]
    fn test_msb_reader_seek() {
        let data = [0x01, 0x02, 0x03];
        let mut reader = MsbBitReader::new(&data);

        reader.read_bits(8).unwrap();
        assert_eq!(reader.position(), 1);

        reader.seek(0);
        assert_eq!(reader.position(), 0);
        assert_eq!(reader.read_bits(8).unwrap(), 0x01);
    }

    #[test]
    fn test_msb_reader_empty() {
        let data: &[u8] = &[];
        let mut reader = MsbBitReader::new(data);

        assert!(!reader.has_more());
        assert!(reader.read_bits(1).is_err());
    }

    #[test]
    fn test_msb_reader_cross_byte() {
        let data = [0b11110000, 0b00001111];
        let mut reader = MsbBitReader::new(&data);

        assert_eq!(reader.read_bits(6).unwrap(), 0b111100);
        assert_eq!(reader.read_bits(6).unwrap(), 0b000000);
    }

    #[test]
    fn test_msb_reader_consume_zero_with_full_buffer() {
        let data = [0x12, 0x34, 0x56, 0x78, 0x9A];
        let mut reader = MsbBitReader::new(&data);
        reader.peek_bits(25).unwrap();
        reader.consume(0);
        assert_eq!(reader.peek_bits(8).unwrap(), 0x12);
    }

    #[test]
    fn test_msb_reader_restart_marker_clears_bit_buffer() {
        let data = [0xAB, 0xFF, 0xD0, 0xCD];
        let mut reader = MsbBitReader::new(&data);

        assert_eq!(reader.read_bits(4).unwrap(), 0b1010);

        assert!(reader.peek_bits(8).is_err());
        assert_eq!(reader.peek_bits(4).unwrap(), 0xB);
        reader.marker(0xD0).unwrap();
        assert_eq!(reader.read_bits(8).unwrap(), 0xCD);
    }

    #[test]
    fn test_msb_reader_restart_marker_mid_byte() {
        let data = [0x12, 0x34, 0xFF, 0xD1, 0xAB];
        let mut reader = MsbBitReader::new(&data);

        assert_eq!(reader.read_bits(16).unwrap(), 0x1234);
        reader.marker(0xD1).unwrap();
        assert_eq!(reader.read_bits(8).unwrap(), 0xAB);
    }
}
