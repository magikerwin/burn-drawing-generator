//! Lightweight in-memory upgrader for Burn `0.16.x` `BinBytesRecorder` / `BinFileRecorder` weights.
//!
//! Between Burn `0.16.1` and Burn `0.21.0`, `TensorData` bytes, shapes, `DType`, and parameter
//! tensors in the bincode wire format stayed identical. Only `[usize; 2]` non-parameter fields
//! on `Conv2d` (`8 -> 5` trailing `0x00` bytes) and `ConvTranspose2d` (`13 -> 7` trailing `0x00`
//! bytes) changed from `[ConstantRecord; 2]` to `EmptyRecord`.

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
    out: Vec<u8>,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            out: Vec::with_capacity(data.len()),
        }
    }

    fn read_varint(&mut self) -> Option<u64> {
        let b = *self.data.get(self.pos)?;
        self.pos += 1;
        match b {
            0..=250 => Some(b as u64),
            251 => {
                let s = self.data.get(self.pos..self.pos + 2)?;
                self.pos += 2;
                Some(u16::from_le_bytes([s[0], s[1]]) as u64)
            }
            252 => {
                let s = self.data.get(self.pos..self.pos + 4)?;
                self.pos += 4;
                Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as u64)
            }
            253 => {
                let s = self.data.get(self.pos..self.pos + 8)?;
                self.pos += 8;
                Some(u64::from_le_bytes([
                    s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
                ]))
            }
            _ => None,
        }
    }

    fn copy_varint(&mut self) -> Option<u64> {
        let start = self.pos;
        let val = self.read_varint()?;
        self.out.extend_from_slice(&self.data[start..self.pos]);
        Some(val)
    }

    fn read_str(&mut self) -> Option<&'a str> {
        let len = self.read_varint()? as usize;
        let s = self.data.get(self.pos..self.pos + len)?;
        self.pos += len;
        core::str::from_utf8(s).ok()
    }

    fn copy_str(&mut self) -> Option<()> {
        let len = self.copy_varint()? as usize;
        let s = self.data.get(self.pos..self.pos + len)?;
        self.pos += len;
        self.out.extend_from_slice(s);
        Some(())
    }

    fn copy_bytes_slice(&mut self, n: usize) -> Option<&'a [u8]> {
        let s = self.data.get(self.pos..self.pos + n)?;
        self.pos += n;
        self.out.extend_from_slice(s);
        Some(s)
    }

    fn copy_zeros(&mut self, n: usize) -> Option<()> {
        let s = self.data.get(self.pos..self.pos + n)?;
        if !s.iter().all(|&b| b == 0) {
            return None;
        }
        self.pos += n;
        self.out.extend_from_slice(s);
        Some(())
    }

    fn trim_zeros(&mut self, old_count: usize, new_count: usize) -> Option<()> {
        let s = self.data.get(self.pos..self.pos + old_count)?;
        if !s.iter().all(|&b| b == 0) {
            return None;
        }
        self.pos += old_count;
        self.out.resize(self.out.len() + new_count, 0);
        Some(())
    }

    fn copy_param(&mut self) -> Option<()> {
        // ParamSerde.id (String)
        self.copy_str()?;
        // TensorData.bytes (Vec<u8>)
        let blen = self.copy_varint()? as usize;
        self.copy_bytes_slice(blen)?;
        // TensorData.shape (Vec<usize>)
        let nd = self.copy_varint()? as usize;
        for _ in 0..nd {
            self.copy_varint()?;
        }
        // TensorData.dtype (DType variant index)
        self.copy_varint()?;
        Some(())
    }

    fn copy_opt_param(&mut self) -> Option<()> {
        let tag = *self.copy_bytes_slice(1)?.first()?;
        match tag {
            0 => Some(()),
            1 => self.copy_param(),
            _ => None,
        }
    }

    fn copy_linear(&mut self) -> Option<()> {
        self.copy_param()?;
        self.copy_opt_param()
    }

    fn copy_conv2d(&mut self) -> Option<()> {
        self.copy_param()?;
        self.copy_opt_param()?;
        self.trim_zeros(8, 5)
    }

    fn copy_conv_transpose2d(&mut self) -> Option<()> {
        self.copy_param()?;
        self.copy_opt_param()?;
        self.trim_zeros(13, 7)
    }

    fn copy_group_norm(&mut self) -> Option<()> {
        self.copy_opt_param()?;
        self.copy_opt_param()?;
        self.copy_zeros(4)
    }

    fn copy_unet_block(&mut self) -> Option<()> {
        self.copy_conv2d()?;
        self.copy_group_norm()?;
        self.copy_conv2d()?;
        self.copy_group_norm()?;
        self.copy_linear()?;
        let has_shortcut = *self.copy_bytes_slice(1)?.first()?;
        match has_shortcut {
            0 => Some(()),
            1 => self.copy_conv2d(),
            _ => None,
        }
    }

    fn copy_self_attn(&mut self) -> Option<()> {
        self.copy_linear()?;
        self.copy_linear()?;
        self.copy_linear()?;
        self.copy_linear()?;
        self.copy_zeros(1) // channels
    }
}

/// Upgrades a Burn `0.16.x` `BinFileRecorder` / `BinBytesRecorder` payload for `Model<B>`
/// (wrapping `UNet<B>`) to Burn `0.21.0` bincode layout in memory.
///
/// Returns `None` immediately if the payload is not from Burn `0.16.x` (zero-copy fast path
/// for native Burn `0.21.0+` weights) or if the stream layout does not match.
pub fn upgrade_burn_016_generator_bin(bytes: &[u8]) -> Option<Vec<u8>> {
    let mut c = Cursor::new(bytes);

    // BurnMetadata: float, int, format, version, settings
    c.copy_str()?;
    c.copy_str()?;
    c.copy_str()?;
    let version = c.read_str()?;
    if !version.starts_with("0.16.") {
        return None;
    }
    const NEW_VER: &[u8] = b"0.21.0";
    c.out.push(NEW_VER.len() as u8);
    c.out.extend_from_slice(NEW_VER);
    c.copy_str()?;

    // Model.unet (UNet<B>)
    c.copy_zeros(1)?; // num_classes
    // time_embed
    c.copy_linear()?;
    c.copy_linear()?;
    c.copy_zeros(1)?; // dim
    // class_embed
    c.copy_param()?; // embedding.weight
    c.copy_linear()?;
    c.copy_zeros(1)?; // dim
    // Encoder
    c.copy_conv2d()?; // conv_in
    c.copy_unet_block()?; // down_block1
    c.copy_conv2d()?; // downsample1
    c.copy_unet_block()?; // down_block2
    c.copy_conv2d()?; // downsample2
    // Bottleneck
    c.copy_unet_block()?; // bottleneck_block
    c.copy_self_attn()?; // bottleneck_attn
    // Decoder
    c.copy_conv_transpose2d()?; // up1
    c.copy_unet_block()?; // up_block1
    c.copy_self_attn()?; // decoder_attn
    c.copy_conv_transpose2d()?; // up2
    c.copy_unet_block()?; // up_block2
    // Output
    c.copy_conv2d()?; // conv_out

    if c.pos != bytes.len() {
        return None;
    }
    Some(c.out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Model;
    use burn::{
        backend::Flex,
        module::Module,
        record::{BinBytesRecorder, FullPrecisionSettings, Recorder},
    };

    #[test]
    fn test_burn_021_weights_bypass_upgrader() {
        let device = Default::default();
        let model = Model::<Flex>::new(&device, 10);
        let recorder = BinBytesRecorder::<FullPrecisionSettings>::default();
        let bytes = recorder.record(model.into_record(), ()).unwrap();
        assert!(upgrade_burn_016_generator_bin(&bytes).is_none());
    }
}
