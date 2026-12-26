use burn::{
    module::Module,
    nn::{
        conv::{Conv2d, Conv2dConfig},
        Embedding, EmbeddingConfig, GroupNorm, GroupNormConfig, Initializer, Linear, LinearConfig,
        PaddingConfig2d,
    },
    prelude::*,
    tensor::activation::{sigmoid, softmax},
};

#[inline]
fn silu<B: Backend, const D: usize>(x: Tensor<B, D>) -> Tensor<B, D> {
    x.clone() * sigmoid(x)
}

/// Backend-agnostic 2x nearest-neighbor spatial upsampling (`[B, C, H, W] -> [B, C, 2*H, 2*W]`).
/// Paired with a 3x3 convolution in the decoder to eliminate `ConvTranspose2d` checkerboard artifacts.
pub fn upsample_nearest_2x<B: Backend>(x: Tensor<B, 4>) -> Tensor<B, 4> {
    let [b, c, h, w] = x.dims();
    let x_h = x.unsqueeze_dim::<5>(3); // [B, C, H, 1, W]
    let x_h = Tensor::cat(vec![x_h.clone(), x_h], 3).reshape([b, c, h * 2, w]);
    let x_w = x_h.unsqueeze_dim::<5>(4); // [B, C, 2*H, W, 1]
    Tensor::cat(vec![x_w.clone(), x_w], 4).reshape([b, c, h * 2, w * 2])
}

/// Sinusoidal time embedding module mapping continuous or discrete scalar timesteps in `[0, 1000]`
/// to high-dimensional conditioning vectors (`dim * 4`).
#[derive(Module, Debug)]
pub struct TimeEmbedding<B: Backend> {
    linear_1: Linear<B>,
    linear_2: Linear<B>,
    dim: usize,
}

impl<B: Backend> TimeEmbedding<B> {
    pub fn new(device: &B::Device, dim: usize) -> Self {
        let linear_1 = LinearConfig::new(dim, dim * 4).init(device);
        let linear_2 = LinearConfig::new(dim * 4, dim * 4).init(device);
        Self {
            linear_1,
            linear_2,
            dim,
        }
    }

    pub fn forward(&self, timesteps: Tensor<B, 1>) -> Tensor<B, 2> {
        let device = timesteps.device();
        let half_dim = self.dim / 2;

        let exponents = Tensor::<B, 1, Int>::arange(0..half_dim as i64, &device)
            .float()
            .mul_scalar(-f32::ln(10000.0) / (half_dim as f32));
        let frequencies = exponents.exp();

        let timesteps = timesteps.unsqueeze_dim::<2>(1); // [B, 1]
        let frequencies = frequencies.unsqueeze_dim::<2>(0); // [1, half_dim]
        let arguments = timesteps.matmul(frequencies);

        let emb = Tensor::cat(vec![arguments.clone().sin(), arguments.cos()], 1);
        let x = silu(self.linear_1.forward(emb));
        self.linear_2.forward(x)
    }
}

/// Class conditioning embedding module with an extra slot at `num_classes` for unconditional CFG.
#[derive(Module, Debug)]
pub struct ClassEmbedding<B: Backend> {
    embedding: Embedding<B>,
    linear: Linear<B>,
    dim: usize,
}

impl<B: Backend> ClassEmbedding<B> {
    pub fn new(device: &B::Device, num_classes: usize, dim: usize) -> Self {
        let embedding = EmbeddingConfig::new(num_classes + 1, dim).init(device);
        let linear = LinearConfig::new(dim, dim * 4).init(device);
        Self {
            embedding,
            linear,
            dim,
        }
    }

    pub fn forward(&self, class_ids: Tensor<B, 1, Int>) -> Tensor<B, 2> {
        let batch_size = class_ids.dims()[0];
        let x = class_ids.unsqueeze_dim::<2>(1);
        let x = self.embedding.forward(x).reshape([batch_size, self.dim]);
        self.linear.forward(x)
    }
}

/// Pre-Norm depthwise-separable residual block with Adaptive Group Normalization (`(1 + gamma) * GN(h) + beta`)
/// and zero-initialized residual exit (`pw2`) + modulation (`ada_proj`) for fast `28x28` and `14x14` stages.
#[derive(Module, Debug)]
pub struct SepAdaResBlock<B: Backend> {
    norm1: GroupNorm<B>,
    dw1: Conv2d<B>,
    pw1: Conv2d<B>,
    norm2: GroupNorm<B>,
    ada_proj: Linear<B>,
    dw2: Conv2d<B>,
    pw2: Conv2d<B>,
    shortcut: Option<Conv2d<B>>,
}

impl<B: Backend> SepAdaResBlock<B> {
    pub fn new(
        device: &B::Device,
        in_channels: usize,
        out_channels: usize,
        cond_dim: usize,
    ) -> Self {
        let norm1 = GroupNormConfig::new(usize::min(8, in_channels), in_channels).init(device);
        let dw1 = Conv2dConfig::new([in_channels, in_channels], [3, 3])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_groups(in_channels)
            .with_bias(false)
            .init(device);
        let pw1 = Conv2dConfig::new([in_channels, out_channels], [1, 1]).init(device);

        let norm2 = GroupNormConfig::new(usize::min(8, out_channels), out_channels).init(device);
        let ada_proj = LinearConfig::new(cond_dim, out_channels * 2)
            .with_initializer(Initializer::Zeros)
            .init(device);
        let dw2 = Conv2dConfig::new([out_channels, out_channels], [3, 3])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_groups(out_channels)
            .with_bias(false)
            .init(device);
        let pw2 = Conv2dConfig::new([out_channels, out_channels], [1, 1])
            .with_initializer(Initializer::Zeros)
            .init(device);

        let shortcut = if in_channels != out_channels {
            Some(Conv2dConfig::new([in_channels, out_channels], [1, 1]).init(device))
        } else {
            None
        };

        Self {
            norm1,
            dw1,
            pw1,
            norm2,
            ada_proj,
            dw2,
            pw2,
            shortcut,
        }
    }

    pub fn forward(&self, x: Tensor<B, 4>, cond: Tensor<B, 2>) -> Tensor<B, 4> {
        let h = silu(self.norm1.forward(x.clone()));
        let h = self.pw1.forward(self.dw1.forward(h));

        let [b, c_out, _, _] = h.dims();
        let h = self.norm2.forward(h);
        let ada = self.ada_proj.forward(cond);
        let gamma = ada.clone().slice([0..b, 0..c_out]).reshape([b, c_out, 1, 1]);
        let beta = ada
            .slice([0..b, c_out..(2 * c_out)])
            .reshape([b, c_out, 1, 1]);
        let h = silu(h * (gamma + 1.0) + beta);
        let h = self.pw2.forward(self.dw2.forward(h));

        let sc = match &self.shortcut {
            Some(conv) => conv.forward(x),
            None => x,
        };
        sc + h
    }
}

/// Pre-Norm dense `3x3` residual block with Adaptive Group Normalization and zero-initialized exit
/// used at the `7x7` global bottleneck where spatial resolution is tiny (`49` tokens) and channel mixing is richest.
#[derive(Module, Debug)]
pub struct AdaResBlock<B: Backend> {
    norm1: GroupNorm<B>,
    conv1: Conv2d<B>,
    norm2: GroupNorm<B>,
    ada_proj: Linear<B>,
    conv2: Conv2d<B>,
    shortcut: Option<Conv2d<B>>,
}

impl<B: Backend> AdaResBlock<B> {
    pub fn new(
        device: &B::Device,
        in_channels: usize,
        out_channels: usize,
        cond_dim: usize,
    ) -> Self {
        let norm1 = GroupNormConfig::new(usize::min(8, in_channels), in_channels).init(device);
        let conv1 = Conv2dConfig::new([in_channels, out_channels], [3, 3])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .init(device);

        let norm2 = GroupNormConfig::new(usize::min(8, out_channels), out_channels).init(device);
        let ada_proj = LinearConfig::new(cond_dim, out_channels * 2)
            .with_initializer(Initializer::Zeros)
            .init(device);
        let conv2 = Conv2dConfig::new([out_channels, out_channels], [3, 3])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_initializer(Initializer::Zeros)
            .init(device);

        let shortcut = if in_channels != out_channels {
            Some(Conv2dConfig::new([in_channels, out_channels], [1, 1]).init(device))
        } else {
            None
        };

        Self {
            norm1,
            conv1,
            norm2,
            ada_proj,
            conv2,
            shortcut,
        }
    }

    pub fn forward(&self, x: Tensor<B, 4>, cond: Tensor<B, 2>) -> Tensor<B, 4> {
        let h = silu(self.norm1.forward(x.clone()));
        let h = self.conv1.forward(h);

        let [b, c_out, _, _] = h.dims();
        let h = self.norm2.forward(h);
        let ada = self.ada_proj.forward(cond);
        let gamma = ada.clone().slice([0..b, 0..c_out]).reshape([b, c_out, 1, 1]);
        let beta = ada
            .slice([0..b, c_out..(2 * c_out)])
            .reshape([b, c_out, 1, 1]);
        let h = silu(h * (gamma + 1.0) + beta);
        let h = self.conv2.forward(h);

        let sc = match &self.shortcut {
            Some(conv) => conv.forward(x),
            None => x,
        };
        sc + h
    }
}

/// Pre-Norm Multi-Head Scaled Dot-Product Self-Attention (`4` heads) for `14x14` and `7x7` feature maps.
/// Coordinates global stroke closure (e.g. closing triangle vertices and symmetric cat ears).
#[derive(Module, Debug)]
pub struct MultiHeadSelfAttention<B: Backend> {
    norm: GroupNorm<B>,
    q_proj: Linear<B>,
    k_proj: Linear<B>,
    v_proj: Linear<B>,
    out_proj: Linear<B>,
    num_heads: usize,
}

impl<B: Backend> MultiHeadSelfAttention<B> {
    pub fn new(device: &B::Device, channels: usize, num_heads: usize) -> Self {
        assert!(
            channels % num_heads == 0,
            "channels ({channels}) must be divisible by num_heads ({num_heads})"
        );
        let norm = GroupNormConfig::new(usize::min(8, channels), channels).init(device);
        let q_proj = LinearConfig::new(channels, channels).init(device);
        let k_proj = LinearConfig::new(channels, channels).init(device);
        let v_proj = LinearConfig::new(channels, channels).init(device);
        let out_proj = LinearConfig::new(channels, channels)
            .with_initializer(Initializer::Zeros)
            .init(device);
        Self {
            norm,
            q_proj,
            k_proj,
            v_proj,
            out_proj,
            num_heads,
        }
    }

    pub fn forward(&self, x: Tensor<B, 4>) -> Tensor<B, 4> {
        let [b, c, h, w] = x.dims();
        let n = h * w;
        let head_dim = c / self.num_heads;

        let x_norm = self
            .norm
            .forward(x.clone())
            .reshape([b, c, n])
            .swap_dims(1, 2); // [B, N, C]

        let q = self
            .q_proj
            .forward(x_norm.clone())
            .reshape([b, n, self.num_heads, head_dim])
            .swap_dims(1, 2); // [B, heads, N, head_dim]
        let k = self
            .k_proj
            .forward(x_norm.clone())
            .reshape([b, n, self.num_heads, head_dim])
            .swap_dims(1, 2);
        let v = self
            .v_proj
            .forward(x_norm)
            .reshape([b, n, self.num_heads, head_dim])
            .swap_dims(1, 2);

        let scale = (head_dim as f64).sqrt();
        let scores = q.matmul(k.swap_dims(2, 3)).div_scalar(scale); // [B, heads, N, N]
        let attn = softmax(scores, 3);
        let ctx = attn
            .matmul(v)
            .swap_dims(1, 2)
            .reshape([b, n, c]); // [B, N, C]

        let out = self
            .out_proj
            .forward(ctx)
            .swap_dims(1, 2)
            .reshape([b, c, h, w]);

        x + out
    }
}

/// Efficient U-Net v2 (`32 -> 64 -> 128`, `2-2-2` residual blocks, `213 MFLOPs`, `~1.13M` params):
/// - Depthwise-separable AdaGN residual blocks at `28x28` and `14x14`
/// - Dense `3x3` AdaGN residual blocks at the `7x7` global bottleneck
/// - 4-head scaled self-attention at `14x14` encoder, `7x7` bottleneck, and `14x14` decoder
/// - `2x` nearest-neighbor upsampling + `3x3` convolution replacing checkerboard `ConvTranspose2d`
#[derive(Module, Debug)]
pub struct UNet<B: Backend> {
    pub num_classes: usize,
    time_embed: TimeEmbedding<B>,
    class_embed: ClassEmbedding<B>,

    // Encoder
    conv_in: Conv2d<B>,
    down1_block1: SepAdaResBlock<B>,
    down1_block2: SepAdaResBlock<B>,
    downsample1: Conv2d<B>,
    down2_block1: SepAdaResBlock<B>,
    down2_block2: SepAdaResBlock<B>,
    encoder_attn: MultiHeadSelfAttention<B>,
    downsample2: Conv2d<B>,

    // Bottleneck (7x7)
    mid_block1: AdaResBlock<B>,
    mid_attn: MultiHeadSelfAttention<B>,
    mid_block2: AdaResBlock<B>,

    // Decoder
    up1_conv: Conv2d<B>,
    up1_block1: SepAdaResBlock<B>,
    up1_block2: SepAdaResBlock<B>,
    decoder_attn: MultiHeadSelfAttention<B>,
    up2_conv: Conv2d<B>,
    up2_block1: SepAdaResBlock<B>,
    up2_block2: SepAdaResBlock<B>,

    // Output Head
    norm_out: GroupNorm<B>,
    conv_out: Conv2d<B>,
}

impl<B: Backend> UNet<B> {
    pub fn new(device: &B::Device, num_classes: usize, base_dim: usize) -> Self {
        let c1 = base_dim;
        let c2 = base_dim * 2;
        let c3 = base_dim * 4;
        let cond_dim = c3;

        let time_embed = TimeEmbedding::new(device, base_dim);
        let class_embed = ClassEmbedding::new(device, num_classes, base_dim);

        let conv_in = Conv2dConfig::new([1, c1], [3, 3])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .init(device);

        let down1_block1 = SepAdaResBlock::new(device, c1, c1, cond_dim);
        let down1_block2 = SepAdaResBlock::new(device, c1, c1, cond_dim);

        let downsample1 = Conv2dConfig::new([c1, c2], [3, 3])
            .with_stride([2, 2])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .init(device);

        let down2_block1 = SepAdaResBlock::new(device, c2, c2, cond_dim);
        let down2_block2 = SepAdaResBlock::new(device, c2, c2, cond_dim);
        let encoder_attn = MultiHeadSelfAttention::new(device, c2, 4);

        let downsample2 = Conv2dConfig::new([c2, c3], [3, 3])
            .with_stride([2, 2])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .init(device);

        let mid_block1 = AdaResBlock::new(device, c3, c3, cond_dim);
        let mid_attn = MultiHeadSelfAttention::new(device, c3, 4);
        let mid_block2 = AdaResBlock::new(device, c3, c3, cond_dim);

        let up1_conv = Conv2dConfig::new([c3, c2], [3, 3])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .init(device);
        let up1_block1 = SepAdaResBlock::new(device, c2 * 2, c2, cond_dim);
        let up1_block2 = SepAdaResBlock::new(device, c2, c2, cond_dim);
        let decoder_attn = MultiHeadSelfAttention::new(device, c2, 4);

        let up2_conv = Conv2dConfig::new([c2, c1], [3, 3])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .init(device);
        let up2_block1 = SepAdaResBlock::new(device, c1 * 2, c1, cond_dim);
        let up2_block2 = SepAdaResBlock::new(device, c1, c1, cond_dim);

        let norm_out = GroupNormConfig::new(usize::min(8, c1), c1).init(device);
        let conv_out = Conv2dConfig::new([c1, 1], [3, 3])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .init(device);

        Self {
            num_classes,
            time_embed,
            class_embed,
            conv_in,
            down1_block1,
            down1_block2,
            downsample1,
            down2_block1,
            down2_block2,
            encoder_attn,
            downsample2,
            mid_block1,
            mid_attn,
            mid_block2,
            up1_conv,
            up1_block1,
            up1_block2,
            decoder_attn,
            up2_conv,
            up2_block1,
            up2_block2,
            norm_out,
            conv_out,
        }
    }

    pub fn forward(
        &self,
        x: Tensor<B, 4>,
        timesteps: Tensor<B, 1>,
        class_ids: Tensor<B, 1, Int>,
    ) -> Tensor<B, 4> {
        let cond = silu(self.time_embed.forward(timesteps) + self.class_embed.forward(class_ids));

        // Encoder 28x28 -> 14x14 -> 7x7
        let h1 = self.conv_in.forward(x);
        let h1 = self.down1_block1.forward(h1, cond.clone());
        let s1 = self.down1_block2.forward(h1, cond.clone());

        let h2 = self.downsample1.forward(s1.clone());
        let h2 = self.down2_block1.forward(h2, cond.clone());
        let h2 = self.down2_block2.forward(h2, cond.clone());
        let s2 = self.encoder_attn.forward(h2);

        // Bottleneck 7x7
        let h3 = self.downsample2.forward(s2.clone());
        let h3 = self.mid_block1.forward(h3, cond.clone());
        let h3 = self.mid_attn.forward(h3);
        let h3 = self.mid_block2.forward(h3, cond.clone());

        // Decoder 7x7 -> 14x14 -> 28x28
        let u1 = self.up1_conv.forward(upsample_nearest_2x(h3));
        let u1 = Tensor::cat(vec![u1, s2], 1);
        let u1 = self.up1_block1.forward(u1, cond.clone());
        let u1 = self.up1_block2.forward(u1, cond.clone());
        let u1 = self.decoder_attn.forward(u1);

        let u2 = self.up2_conv.forward(upsample_nearest_2x(u1));
        let u2 = Tensor::cat(vec![u2, s1], 1);
        let u2 = self.up2_block1.forward(u2, cond.clone());
        let u2 = self.up2_block2.forward(u2, cond);

        self.conv_out.forward(silu(self.norm_out.forward(u2)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::Flex;

    #[test]
    fn test_upsample_nearest_2x_exact() {
        let device = Default::default();
        let x = Tensor::<Flex, 1>::from_floats([1.0, 2.0, 3.0, 4.0], &device).reshape([1, 1, 2, 2]);
        let up = upsample_nearest_2x(x);
        assert_eq!(up.dims(), [1, 1, 4, 4]);
        let vals = up.into_data().into_vec::<f32>().unwrap();
        assert_eq!(
            vals,
            vec![
                1.0, 1.0, 2.0, 2.0,
                1.0, 1.0, 2.0, 2.0,
                3.0, 3.0, 4.0, 4.0,
                3.0, 3.0, 4.0, 4.0,
            ]
        );
    }

    #[test]
    fn test_multihead_attention_zero_init_identity_and_shapes() {
        let device = Default::default();
        let attn = MultiHeadSelfAttention::<Flex>::new(&device, 64, 4);
        let input = Tensor::<Flex, 4>::random(
            [2, 64, 14, 14],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device,
        );
        let output = attn.forward(input.clone());
        assert_eq!(output.dims(), [2, 64, 14, 14]);
        // Zero-initialized out_proj guarantees exact residual identity at step 0
        let max_diff = (output - input)
            .abs()
            .into_data()
            .into_vec::<f32>()
            .unwrap()
            .into_iter()
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-6, "Expected zero-init identity, got max_diff={max_diff}");
    }

    #[test]
    fn test_efficient_unet_v2_shapes_and_param_budget() {
        let device = Default::default();
        let unet = UNet::<Flex>::new(&device, 25, 32);
        let params = unet.num_params();
        // ~1.13M parameters (~4.3 MB FP32), compact enough for mobile LTE WASM
        assert!(
            (900_000..1_350_000).contains(&params),
            "Unexpected parameter count: {params}"
        );

        let x = Tensor::<Flex, 4>::random(
            [2, 1, 28, 28],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device,
        );
        let t = Tensor::<Flex, 1>::from_floats([250.5, 750.25], &device);
        let c = Tensor::<Flex, 1, Int>::from_ints([0, 25], &device);
        let out = unet.forward(x, t, c);
        assert_eq!(out.dims(), [2, 1, 28, 28]);
        let vals = out.into_data().into_vec::<f32>().unwrap();
        assert!(vals.iter().all(|v| v.is_finite()));
    }
}
