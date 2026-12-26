use std::collections::HashMap;
use std::env;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::{
    backend::Flex,
    data::dataset::{
        vision::{MnistDataset, MnistItem},
        Dataset,
    },
    module::Module,
    nn::{
        conv::{Conv2d, Conv2dConfig},
        BatchNorm, BatchNormConfig, Dropout, DropoutConfig, Linear, LinearConfig, PaddingConfig2d,
    },
    prelude::*,
    record::{BinBytesRecorder, FullPrecisionSettings, Recorder},
    tensor::activation::{relu, softmax},
};

type EvalBackend = Flex;

use rust::{
    emnist::{EmnistDataset, EMNIST_CLASSES},
    inference::generate_batch_from_noise,
    model::Model as GeneratorModel,
    quickdraw::{QuickDrawDataset, QUICKDRAW_CLASSES, VAL_SAMPLES_PER_CLASS},
};

// ============================================================================
// Self-contained Classifier Oracle (matches magikerwin/burn-drawing-classifier)
// ============================================================================

const FEAT_DIM: usize = 96;
const CLASSIFIER_RELEASE_TAG: &str = "v1.3.0";

#[derive(Module, Debug)]
struct SeparableConv2d<B: Backend> {
    depthwise: Conv2d<B>,
    dw_bn: BatchNorm<B>,
    pointwise: Conv2d<B>,
    pw_bn: BatchNorm<B>,
}

impl<B: Backend> SeparableConv2d<B> {
    fn new(device: &B::Device, in_channels: usize, out_channels: usize, stride: [usize; 2]) -> Self {
        let depthwise = Conv2dConfig::new([in_channels, in_channels], [3, 3])
            .with_stride(stride)
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .with_groups(in_channels)
            .init(device);
        let dw_bn = BatchNormConfig::new(in_channels).init(device);

        let pointwise = Conv2dConfig::new([in_channels, out_channels], [1, 1])
            .with_stride([1, 1])
            .init(device);
        let pw_bn = BatchNormConfig::new(out_channels).init(device);

        Self {
            depthwise,
            dw_bn,
            pointwise,
            pw_bn,
        }
    }

    fn forward(&self, input: Tensor<B, 4>) -> Tensor<B, 4> {
        let x = self.depthwise.forward(input);
        let x = self.dw_bn.forward(x);
        let x = relu(x);
        let x = self.pointwise.forward(x);
        self.pw_bn.forward(x)
    }
}

#[derive(Module, Debug)]
struct ClassifierModel<B: Backend> {
    stem_conv: Conv2d<B>,
    stem_bn: BatchNorm<B>,
    conv1: SeparableConv2d<B>,
    proj1: Conv2d<B>,
    proj1_bn: BatchNorm<B>,
    conv2: SeparableConv2d<B>,
    proj2: Conv2d<B>,
    proj2_bn: BatchNorm<B>,
    conv3: SeparableConv2d<B>,
    #[allow(dead_code)]
    dropout: Dropout,
    fc: Linear<B>,
}

impl<B: Backend> ClassifierModel<B> {
    fn new(device: &B::Device, num_classes: usize) -> Self {
        let stem_conv = Conv2dConfig::new([1, 24], [3, 3])
            .with_stride([1, 1])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .init(device);
        let stem_bn = BatchNormConfig::new(24).init(device);

        let conv1 = SeparableConv2d::new(device, 24, 48, [2, 2]);
        let proj1 = Conv2dConfig::new([24, 48], [1, 1]).with_stride([2, 2]).init(device);
        let proj1_bn = BatchNormConfig::new(48).init(device);

        let conv2 = SeparableConv2d::new(device, 48, 96, [2, 2]);
        let proj2 = Conv2dConfig::new([48, 96], [1, 1]).with_stride([2, 2]).init(device);
        let proj2_bn = BatchNormConfig::new(96).init(device);

        let conv3 = SeparableConv2d::new(device, 96, 96, [1, 1]);

        let dropout = DropoutConfig::new(0.5).init();
        let fc = LinearConfig::new(FEAT_DIM, num_classes).init(device);

        Self {
            stem_conv,
            stem_bn,
            conv1,
            proj1,
            proj1_bn,
            conv2,
            proj2,
            proj2_bn,
            conv3,
            dropout,
            fc,
        }
    }

    /// Deterministic inference forward returning `(logits, penultimate_96d_features)` without dropout.
    fn forward_with_features(&self, input: Tensor<B, 4>) -> (Tensor<B, 2>, Tensor<B, 2>) {
        let x = relu(self.stem_bn.forward(self.stem_conv.forward(input)));

        let y = self.conv1.forward(x.clone());
        let shortcut = self.proj1_bn.forward(self.proj1.forward(x));
        let x = relu(y + shortcut);

        let y = self.conv2.forward(x.clone());
        let shortcut = self.proj2_bn.forward(self.proj2.forward(x));
        let x = relu(y + shortcut);

        let y = self.conv3.forward(x.clone());
        let x = relu(y + x);

        let x = x.mean_dim(2).mean_dim(3);
        let batch = x.dims()[0];
        let features = x.reshape([batch, FEAT_DIM]);
        let logits = self.fc.forward(features.clone());
        (logits, features)
    }
}

// ============================================================================
// Pure-Rust f64 Feature-FID & Diversity Math
// ============================================================================

fn mean_and_cov(feats: &[[f32; FEAT_DIM]]) -> ([f64; FEAT_DIM], Vec<f64>) {
    let n = feats.len();
    assert!(n >= 2, "Need at least 2 feature vectors to compute covariance");
    let nf = n as f64;
    let mut mean = [0.0f64; FEAT_DIM];
    for f in feats {
        for d in 0..FEAT_DIM {
            mean[d] += f[d] as f64;
        }
    }
    for m in &mut mean {
        *m /= nf;
    }

    let mut cov = vec![0.0f64; FEAT_DIM * FEAT_DIM];
    let denom = nf - 1.0;
    for f in feats {
        let mut centered = [0.0f64; FEAT_DIM];
        for d in 0..FEAT_DIM {
            centered[d] = f[d] as f64 - mean[d];
        }
        for i in 0..FEAT_DIM {
            let ci = centered[i];
            let row = i * FEAT_DIM;
            for j in i..FEAT_DIM {
                cov[row + j] += ci * centered[j];
            }
        }
    }
    for i in 0..FEAT_DIM {
        for j in i..FEAT_DIM {
            let val = cov[i * FEAT_DIM + j] / denom;
            cov[i * FEAT_DIM + j] = val;
            cov[j * FEAT_DIM + i] = val;
        }
        cov[i * FEAT_DIM + i] += 1e-6;
    }
    (mean, cov)
}

/// Cyclic Jacobi eigendecomposition for a real symmetric `n x n` matrix.
/// Returns `(eigenvalues, eigenvectors_row_major)` where column `k` is eigenvector `k`.
fn symmetric_jacobi_eigen(a_in: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a_in.to_vec();
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }

    const MAX_SWEEPS: usize = 50;
    const TOL: f64 = 1e-12;

    for _ in 0..MAX_SWEEPS {
        let mut max_off = 0.0f64;
        for p in 0..n {
            let row_p = p * n;
            for q in (p + 1)..n {
                let val = a[row_p + q].abs();
                if val > max_off {
                    max_off = val;
                }
            }
        }
        if max_off < TOL {
            break;
        }

        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() < 1e-15 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for k in 0..n {
                    if k != p && k != q {
                        let akp = a[k * n + p];
                        let akq = a[k * n + q];
                        let new_kp = c * akp - s * akq;
                        let new_kq = s * akp + c * akq;
                        a[k * n + p] = new_kp;
                        a[p * n + k] = new_kp;
                        a[k * n + q] = new_kq;
                        a[q * n + k] = new_kq;
                    }
                }
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }

    let evals: Vec<f64> = (0..n).map(|i| a[i * n + i]).collect();
    (evals, v)
}

fn matmul_sq(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; n * n];
    for i in 0..n {
        let ai = i * n;
        let oi = i * n;
        for k in 0..n {
            let aik = a[ai + k];
            if aik == 0.0 {
                continue;
            }
            let bk = k * n;
            for j in 0..n {
                out[oi + j] += aik * b[bk + j];
            }
        }
    }
    out
}

fn compute_feature_fid_and_diversity(
    real: &[[f32; FEAT_DIM]],
    generated: &[[f32; FEAT_DIM]],
) -> (f64, f64) {
    let (mu_r, cov_r) = mean_and_cov(real);
    let (mu_g, cov_g) = mean_and_cov(generated);

    let mut diff_sq = 0.0f64;
    let mut tr_r = 0.0f64;
    let mut tr_g = 0.0f64;
    for d in 0..FEAT_DIM {
        let diff = mu_r[d] - mu_g[d];
        diff_sq += diff * diff;
        tr_r += cov_r[d * FEAT_DIM + d];
        tr_g += cov_g[d * FEAT_DIM + d];
    }

    // Sigma_r^{1/2} = Q diag(sqrt(max(lambda, 0))) Q^T
    let (evals_r, q_r) = symmetric_jacobi_eigen(&cov_r, FEAT_DIM);
    let sqrt_evals_r: Vec<f64> = evals_r.iter().map(|&l| l.max(0.0).sqrt()).collect();
    let mut sqrt_r = vec![0.0f64; FEAT_DIM * FEAT_DIM];
    for i in 0..FEAT_DIM {
        for j in i..FEAT_DIM {
            let mut sum = 0.0f64;
            for k in 0..FEAT_DIM {
                sum += q_r[i * FEAT_DIM + k] * sqrt_evals_r[k] * q_r[j * FEAT_DIM + k];
            }
            sqrt_r[i * FEAT_DIM + j] = sum;
            sqrt_r[j * FEAT_DIM + i] = sum;
        }
    }

    // M = Sigma_r^{1/2} Sigma_g Sigma_r^{1/2} (symmetrized)
    let tmp = matmul_sq(&sqrt_r, &cov_g, FEAT_DIM);
    let mut m = matmul_sq(&tmp, &sqrt_r, FEAT_DIM);
    for i in 0..FEAT_DIM {
        for j in i..FEAT_DIM {
            let sym = 0.5 * (m[i * FEAT_DIM + j] + m[j * FEAT_DIM + i]);
            m[i * FEAT_DIM + j] = sym;
            m[j * FEAT_DIM + i] = sym;
        }
    }

    let (evals_m, _) = symmetric_jacobi_eigen(&m, FEAT_DIM);
    let tr_sqrt: f64 = evals_m.iter().map(|&l| l.max(0.0).sqrt()).sum();

    let fid = (diff_sq + tr_r + tr_g - 2.0 * tr_sqrt).max(0.0);
    let diversity = tr_g / tr_r.max(1e-12);
    (fid, diversity)
}

/// Diagonal-marginal Fréchet distance: robust for per-class evaluation with small N (e.g. 12–20).
fn compute_diag_frechet(real: &[[f32; FEAT_DIM]], generated: &[[f32; FEAT_DIM]]) -> f64 {
    if real.len() < 2 || generated.len() < 2 {
        return 0.0;
    }
    let stats = |xs: &[[f32; FEAT_DIM]]| -> ([f64; FEAT_DIM], [f64; FEAT_DIM]) {
        let nf = xs.len() as f64;
        let mut mu = [0.0f64; FEAT_DIM];
        for x in xs {
            for d in 0..FEAT_DIM {
                mu[d] += x[d] as f64;
            }
        }
        for m in &mut mu {
            *m /= nf;
        }
        let mut var = [0.0f64; FEAT_DIM];
        for x in xs {
            for d in 0..FEAT_DIM {
                let diff = x[d] as f64 - mu[d];
                var[d] += diff * diff;
            }
        }
        let denom = nf - 1.0;
        for v in &mut var {
            *v = (*v / denom).max(0.0).sqrt();
        }
        (mu, var)
    };
    let (mu_r, std_r) = stats(real);
    let (mu_g, std_g) = stats(generated);
    let mut dist = 0.0f64;
    for d in 0..FEAT_DIM {
        let dm = mu_r[d] - mu_g[d];
        let ds = std_r[d] - std_g[d];
        dist += dm * dm + ds * ds;
    }
    dist
}

// ============================================================================
// Evaluation Utilities
// ============================================================================

fn ensure_weight_file(path: &Path, download_url: &str) {
    if path.exists() {
        return;
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).ok();
    }
    println!("Downloading weights from {} ...", download_url);
    let client = reqwest::blocking::Client::new();
    let resp = client
        .get(download_url)
        .send()
        .unwrap_or_else(|e| panic!("Failed HTTP request to {}: {}", download_url, e));
    if !resp.status().is_success() {
        panic!("Failed to download {}: HTTP {}", download_url, resp.status());
    }
    let bytes = resp.bytes().expect("Failed reading response bytes");
    let mut file = File::create(path).expect("Failed creating weight file");
    file.write_all(&bytes).expect("Failed writing weight file");
}

fn upgrade_burn_016_classifier_bin(bytes: &[u8]) -> Option<Vec<u8>> {
    fn read_varint(data: &[u8], pos: &mut usize) -> Option<u64> {
        let b = *data.get(*pos)?;
        *pos += 1;
        match b {
            0..=250 => Some(b as u64),
            251 => {
                let s = data.get(*pos..*pos + 2)?;
                *pos += 2;
                Some(u16::from_le_bytes([s[0], s[1]]) as u64)
            }
            252 => {
                let s = data.get(*pos..*pos + 4)?;
                *pos += 4;
                Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as u64)
            }
            253 => {
                let s = data.get(*pos..*pos + 8)?;
                *pos += 8;
                Some(u64::from_le_bytes([
                    s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
                ]))
            }
            _ => None,
        }
    }
    fn copy_varint(data: &[u8], pos: &mut usize, out: &mut Vec<u8>) -> Option<u64> {
        let start = *pos;
        let v = read_varint(data, pos)?;
        out.extend_from_slice(&data[start..*pos]);
        Some(v)
    }
    fn copy_str(data: &[u8], pos: &mut usize, out: &mut Vec<u8>) -> Option<()> {
        let len = copy_varint(data, pos, out)? as usize;
        let s = data.get(*pos..*pos + len)?;
        *pos += len;
        out.extend_from_slice(s);
        Some(())
    }
    fn copy_zeros(data: &[u8], pos: &mut usize, out: &mut Vec<u8>, n: usize) -> Option<()> {
        let s = data.get(*pos..*pos + n)?;
        if !s.iter().all(|&b| b == 0) {
            return None;
        }
        *pos += n;
        out.extend_from_slice(s);
        Some(())
    }
    fn trim_zeros(
        data: &[u8],
        pos: &mut usize,
        out: &mut Vec<u8>,
        old_n: usize,
        new_n: usize,
    ) -> Option<()> {
        let s = data.get(*pos..*pos + old_n)?;
        if !s.iter().all(|&b| b == 0) {
            return None;
        }
        *pos += old_n;
        out.resize(out.len() + new_n, 0);
        Some(())
    }
    fn copy_param(data: &[u8], pos: &mut usize, out: &mut Vec<u8>) -> Option<()> {
        copy_str(data, pos, out)?;
        let blen = copy_varint(data, pos, out)? as usize;
        let b = data.get(*pos..*pos + blen)?;
        *pos += blen;
        out.extend_from_slice(b);
        let nd = copy_varint(data, pos, out)? as usize;
        for _ in 0..nd {
            copy_varint(data, pos, out)?;
        }
        copy_varint(data, pos, out)?;
        Some(())
    }
    fn copy_opt_param(data: &[u8], pos: &mut usize, out: &mut Vec<u8>) -> Option<()> {
        let tag = *data.get(*pos)?;
        *pos += 1;
        out.push(tag);
        match tag {
            0 => Some(()),
            1 => copy_param(data, pos, out),
            _ => None,
        }
    }
    fn copy_conv2d(data: &[u8], pos: &mut usize, out: &mut Vec<u8>) -> Option<()> {
        copy_param(data, pos, out)?;
        copy_opt_param(data, pos, out)?;
        trim_zeros(data, pos, out, 8, 5)
    }
    fn copy_bn(data: &[u8], pos: &mut usize, out: &mut Vec<u8>) -> Option<()> {
        copy_param(data, pos, out)?;
        copy_param(data, pos, out)?;
        copy_param(data, pos, out)?;
        copy_param(data, pos, out)?;
        copy_zeros(data, pos, out, 2)
    }
    fn copy_sep(data: &[u8], pos: &mut usize, out: &mut Vec<u8>) -> Option<()> {
        copy_conv2d(data, pos, out)?;
        copy_bn(data, pos, out)?;
        copy_conv2d(data, pos, out)?;
        copy_bn(data, pos, out)
    }

    let mut pos = 0usize;
    let mut out = Vec::with_capacity(bytes.len());
    copy_str(bytes, &mut pos, &mut out)?;
    copy_str(bytes, &mut pos, &mut out)?;
    copy_str(bytes, &mut pos, &mut out)?;
    let ver_len = read_varint(bytes, &mut pos)? as usize;
    let ver = core::str::from_utf8(bytes.get(pos..pos + ver_len)?).ok()?;
    pos += ver_len;
    if !ver.starts_with("0.16.") {
        return None;
    }
    const NEW_VER: &[u8] = b"0.21.0";
    out.push(NEW_VER.len() as u8);
    out.extend_from_slice(NEW_VER);
    copy_str(bytes, &mut pos, &mut out)?;

    // ClassifierModel field order
    copy_conv2d(bytes, &mut pos, &mut out)?; // stem_conv
    copy_bn(bytes, &mut pos, &mut out)?; // stem_bn
    copy_sep(bytes, &mut pos, &mut out)?; // conv1
    copy_conv2d(bytes, &mut pos, &mut out)?; // proj1
    copy_bn(bytes, &mut pos, &mut out)?; // proj1_bn
    copy_sep(bytes, &mut pos, &mut out)?; // conv2
    copy_conv2d(bytes, &mut pos, &mut out)?; // proj2
    copy_bn(bytes, &mut pos, &mut out)?; // proj2_bn
    copy_sep(bytes, &mut pos, &mut out)?; // conv3
    copy_zeros(bytes, &mut pos, &mut out, 1)?; // dropout
    copy_param(bytes, &mut pos, &mut out)?; // fc.weight
    copy_opt_param(bytes, &mut pos, &mut out)?; // fc.bias

    if pos != bytes.len() {
        return None;
    }
    Some(out)
}

fn load_generator(
    dataset: &str,
    num_classes: usize,
    use_release_gen: bool,
    device: &burn::tensor::Device<EvalBackend>,
) -> (GeneratorModel<EvalBackend>, PathBuf) {
    let local_trained = PathBuf::from(format!("./target/{dataset}-model/model.bin"));
    let gen_path = if !use_release_gen && local_trained.exists() {
        local_trained
    } else {
        let version = fs::read_to_string("docs/weights-version.txt")
            .unwrap_or_else(|_| "v0.4.0".to_string())
            .trim()
            .to_string();
        let cached = PathBuf::from(format!("./target/eval_weights/generator/{dataset}-model.bin"));
        let url = format!(
            "https://github.com/magikerwin/burn-drawing-generator/releases/download/{version}/{dataset}-model.bin"
        );
        ensure_weight_file(&cached, &url);
        cached
    };

    let raw_bytes = fs::read(&gen_path)
        .unwrap_or_else(|e| panic!("Failed reading generator weights {:?}: {:?}", gen_path, e));
    let bytes = model_shared::upgrade_burn_016_generator_bin(&raw_bytes).unwrap_or(raw_bytes);
    let recorder = BinBytesRecorder::<FullPrecisionSettings>::default();
    let record = recorder
        .load(bytes, device)
        .unwrap_or_else(|e| panic!("Failed loading generator weights {:?}: {:?}", gen_path, e));
    let model = GeneratorModel::<EvalBackend>::new(device, num_classes).load_record(record);
    (model, gen_path)
}

fn load_classifier(
    dataset: &str,
    num_classes: usize,
    device: &burn::tensor::Device<EvalBackend>,
) -> ClassifierModel<EvalBackend> {
    let cached = PathBuf::from(format!("./target/eval_weights/classifier/{dataset}-model.bin"));
    let url = format!(
        "https://github.com/magikerwin/burn-drawing-classifier/releases/download/{CLASSIFIER_RELEASE_TAG}/{dataset}-model.bin"
    );
    ensure_weight_file(&cached, &url);

    let raw_bytes = fs::read(&cached)
        .unwrap_or_else(|e| panic!("Failed reading classifier weights {:?}: {:?}", cached, e));
    let bytes = upgrade_burn_016_classifier_bin(&raw_bytes).unwrap_or(raw_bytes);
    let recorder = BinBytesRecorder::<FullPrecisionSettings>::default();
    let record = recorder
        .load(bytes, device)
        .unwrap_or_else(|e| panic!("Failed loading classifier weights {:?}: {:?}", cached, e));
    ClassifierModel::<EvalBackend>::new(device, num_classes).load_record(record)
}

/// Evaluates a batch of `[0..255]` images with dataset-appropriate classifier scaling:
/// - MNIST & EMNIST classifiers expect `[0.0..255.0]`
/// - QuickDraw classifier expects `[0.0..1.0]`
fn classify_batch_with_features(
    classifier: &ClassifierModel<EvalBackend>,
    dataset: &str,
    pixels_batch: &[Vec<f32>],
    device: &burn::tensor::Device<EvalBackend>,
) -> (Vec<Vec<f32>>, Vec<[f32; FEAT_DIM]>) {
    let batch_size = pixels_batch.len();
    let normalize_to_one = dataset == "quickdraw";
    let mut flat = Vec::with_capacity(batch_size * 784);
    for pixels in pixels_batch {
        for &val in pixels {
            flat.push(if normalize_to_one { val / 255.0 } else { val });
        }
    }
    let tensor = Tensor::<EvalBackend, 1>::from_floats(flat.as_slice(), device)
        .reshape([batch_size, 1, 28, 28]);
    let (logits, features) = classifier.forward_with_features(tensor);

    let num_classes = logits.dims()[1];
    let probs_flat = softmax(logits, 1)
        .into_data()
        .into_vec::<f32>()
        .expect("Failed reading classifier probabilities");
    let feats_flat = features
        .into_data()
        .into_vec::<f32>()
        .expect("Failed reading classifier features");

    let mut probs = Vec::with_capacity(batch_size);
    let mut feats = Vec::with_capacity(batch_size);
    for i in 0..batch_size {
        probs.push(probs_flat[i * num_classes..(i + 1) * num_classes].to_vec());
        let mut f = [0.0f32; FEAT_DIM];
        f.copy_from_slice(&feats_flat[i * FEAT_DIM..(i + 1) * FEAT_DIM]);
        feats.push(f);
    }
    (probs, feats)
}

/// Loads up to `max_total` balanced validation items for `eval_class_ids`, normalized into `[0.0..255.0]` pixels.
fn load_real_validation_samples(
    dataset: &str,
    num_classes: usize,
    eval_class_ids: &[usize],
    max_total: usize,
) -> Vec<(usize, Vec<f32>)> {
    let active_classes = eval_class_ids.len().max(1);
    let per_class_cap = ((max_total + active_classes - 1) / active_classes).max(2);
    let mut per_class_counts = vec![0usize; num_classes];
    let mut out = Vec::new();

    let push_item = |item: MnistItem,
                     counts: &mut [usize],
                     acc: &mut Vec<(usize, Vec<f32>)>,
                     cap: usize| {
        let lbl = item.label as usize;
        if lbl >= num_classes || !eval_class_ids.contains(&lbl) || counts[lbl] >= cap {
            return;
        }
        let max_px = item
            .image
            .iter()
            .flat_map(|r| r.iter())
            .fold(0.0f32, |m, &v| m.max(v));
        let scale = if max_px <= 1.0 && max_px > 0.0 { 255.0 } else { 1.0 };
        let mut pixels = Vec::with_capacity(784);
        for y in 0..28 {
            for x in 0..28 {
                pixels.push((item.image[y][x] * scale).clamp(0.0, 255.0));
            }
        }
        counts[lbl] += 1;
        acc.push((lbl, pixels));
    };

    match dataset {
        "mnist" => {
            let ds = MnistDataset::test();
            for i in 0..ds.len() {
                if let Some(item) = ds.get(i) {
                    push_item(item, &mut per_class_counts, &mut out, per_class_cap);
                    if out.len() >= max_total
                        && eval_class_ids.iter().all(|&c| per_class_counts[c] >= per_class_cap)
                    {
                        break;
                    }
                }
            }
        }
        "emnist" => {
            let ds = EmnistDataset::new(false);
            for i in 0..ds.len() {
                if let Some(item) = ds.get(i) {
                    push_item(item, &mut per_class_counts, &mut out, per_class_cap);
                    if out.len() >= max_total
                        && eval_class_ids.iter().all(|&c| per_class_counts[c] >= per_class_cap)
                    {
                        break;
                    }
                }
            }
        }
        "quickdraw" => {
            let qd_per_class = per_class_cap.min(VAL_SAMPLES_PER_CLASS);
            let subset = if eval_class_ids.len() < num_classes {
                Some(eval_class_ids)
            } else {
                None
            };
            let ds = QuickDrawDataset::new_for_classes(false, qd_per_class, subset);
            for i in 0..ds.len() {
                if let Some(item) = ds.get(i) {
                    push_item(item, &mut per_class_counts, &mut out, qd_per_class);
                }
            }
        }
        other => panic!("Unsupported dataset: {}", other),
    }

    out
}

struct DatasetSummary {
    top1_acc: f32,
    top3_acc: f32,
    mean_conf: f32,
    feature_fid: Option<f64>,
    diversity_ratio: Option<f64>,
    elapsed_secs: f32,
}

#[allow(clippy::too_many_arguments)]
fn evaluate_dataset(
    dataset: &str,
    samples_per_class: usize,
    steps: usize,
    schedule: &str,
    sampler: &str,
    prediction_type: &str,
    cfg_scale: f32,
    seed: u64,
    use_release_gen: bool,
    class_filter: Option<&[String]>,
    dump_json: Option<&str>,
    enable_fid: bool,
    real_samples: usize,
    fid_json: Option<&str>,
) -> DatasetSummary {
    let device = burn::tensor::Device::<EvalBackend>::default();
    let classes: Vec<String> = match dataset {
        "mnist" => (0..10).map(|i| i.to_string()).collect(),
        "emnist" => EMNIST_CLASSES.iter().map(|s| s.to_string()).collect(),
        "quickdraw" => QUICKDRAW_CLASSES.iter().map(|s| s.to_string()).collect(),
        other => panic!("Unsupported dataset: {}", other),
    };
    let num_classes = classes.len();
    let eval_class_ids: Vec<usize> = match class_filter {
        Some(filter) => (0..num_classes)
            .filter(|&c| filter.iter().any(|f| f.eq_ignore_ascii_case(&classes[c])))
            .collect(),
        None => (0..num_classes).collect(),
    };

    let (gen_model, gen_path) = load_generator(dataset, num_classes, use_release_gen, &device);
    let cls_model = load_classifier(dataset, num_classes, &device);

    println!(
        "\n--- Evaluating [{}] | {} classes x {} samples = {} drawings | weights: {} ---",
        dataset.to_uppercase(),
        eval_class_ids.len(),
        samples_per_class,
        eval_class_ids.len() * samples_per_class,
        gen_path.display()
    );

    let start = Instant::now();
    let mut total = 0usize;
    let mut top1_hits = 0usize;
    let mut top3_hits = 0usize;
    let mut target_prob_sum = 0.0f32;
    let mut bg_haze_sum = 0.0f32;
    let mut bg_count = 0usize;
    let mut fg_intensity_sum = 0.0f32;
    let mut fg_count = 0usize;

    let mut per_class_correct = vec![0usize; num_classes];
    let mut per_class_top3 = vec![0usize; num_classes];
    let mut per_class_conf = vec![0.0f32; num_classes];
    let mut gen_feats_all: Vec<[f32; FEAT_DIM]> = Vec::new();
    let mut gen_feats_by_class: Vec<Vec<[f32; FEAT_DIM]>> = vec![Vec::new(); num_classes];
    let mut confusions: HashMap<(usize, usize), usize> = HashMap::new();
    let mut dumped_records: Vec<serde_json::Value> = Vec::new();

    // Build deterministic initial noise tensors per (class_id, sample_idx)
    let mut jobs: Vec<(usize, usize, Tensor<EvalBackend, 4>)> =
        Vec::with_capacity(eval_class_ids.len() * samples_per_class);
    for &class_id in &eval_class_ids {
        for sample_idx in 0..samples_per_class {
            let sample_seed = seed
                .wrapping_mul(1_000_003)
                .wrapping_add((class_id as u64) * 10_007)
                .wrapping_add(sample_idx as u64);
            EvalBackend::seed(&device, sample_seed);
            let x_init = Tensor::<EvalBackend, 4>::random(
                [1, 1, 28, 28],
                burn::tensor::Distribution::Normal(0.0, 1.0),
                &device,
            );
            jobs.push((class_id, sample_idx, x_init));
        }
    }

    const EVAL_BATCH_SIZE: usize = 64;
    for chunk in jobs.chunks(EVAL_BATCH_SIZE) {
        let batch_classes: Vec<usize> = chunk.iter().map(|(c, _, _)| *c).collect();
        let batch_samples: Vec<usize> = chunk.iter().map(|(_, s, _)| *s).collect();
        let batch_x = Tensor::cat(chunk.iter().map(|(_, _, t)| t.clone()).collect(), 0);

        let generated_batch = generate_batch_from_noise(
            &gen_model,
            &device,
            batch_x,
            &batch_classes,
            steps,
            schedule,
            sampler,
            prediction_type,
            cfg_scale,
        );

        let (probs_batch, feats_batch) =
            classify_batch_with_features(&cls_model, dataset, &generated_batch, &device);

        for (((&class_id, &sample_idx), final_pixels), (probs, feat)) in batch_classes
            .iter()
            .zip(batch_samples.iter())
            .zip(generated_batch.iter())
            .zip(probs_batch.into_iter().zip(feats_batch.into_iter()))
        {
            for &px in final_pixels {
                if px < 64.0 {
                    bg_haze_sum += px;
                    bg_count += 1;
                } else if px > 128.0 {
                    fg_intensity_sum += px;
                    fg_count += 1;
                }
            }

            if enable_fid {
                gen_feats_all.push(feat);
                gen_feats_by_class[class_id].push(feat);
            }

            let target_prob = probs[class_id];
            target_prob_sum += target_prob;
            per_class_conf[class_id] += target_prob;

            let mut ranked: Vec<(usize, f32)> = probs.into_iter().enumerate().collect();
            ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

            let pred_top1 = ranked[0].0;
            if pred_top1 == class_id {
                top1_hits += 1;
                per_class_correct[class_id] += 1;
            } else {
                *confusions.entry((class_id, pred_top1)).or_insert(0) += 1;
            }
            if ranked.iter().take(3).any(|&(idx, _)| idx == class_id) {
                top3_hits += 1;
                per_class_top3[class_id] += 1;
            }

            if dump_json.is_some() {
                dumped_records.push(serde_json::json!({
                    "class": classes[class_id],
                    "sample_idx": sample_idx,
                    "pred": classes[pred_top1],
                    "target_prob": target_prob,
                    "pred_prob": ranked[0].1,
                    "pixels": final_pixels.iter().map(|&v| v.round() as u8).collect::<Vec<u8>>(),
                }));
            }

            total += 1;
        }
    }

    if let Some(path) = dump_json {
        if let Some(parent) = Path::new(path).parent() {
            fs::create_dir_all(parent).ok();
        }
        let json_str = serde_json::to_string(&dumped_records).expect("JSON serialize failed");
        fs::write(path, json_str).expect("Failed writing dump json");
    }

    let elapsed_secs = start.elapsed().as_secs_f32();
    let top1_acc = (top1_hits as f32 / total as f32) * 100.0;
    let top3_acc = (top3_hits as f32 / total as f32) * 100.0;
    let mean_conf = (target_prob_sum / total as f32) * 100.0;
    let bg_haze = if bg_count > 0 { bg_haze_sum / bg_count as f32 } else { 0.0 };
    let fg_sharpness = if fg_count > 0 { fg_intensity_sum / fg_count as f32 } else { 0.0 };

    println!(
        "  Top-1 CAS: {:5.1}% | Top-3 CAS: {:5.1}% | Mean Target Conf: {:5.1}% | BG Haze (0-255): {:4.2} | FG Intensity: {:5.1} | {:.1}s",
        top1_acc, top3_acc, mean_conf, bg_haze, fg_sharpness, elapsed_secs
    );

    // Optional Feature-FID & Diversity evaluation against real validation split
    let mut feature_fid = None;
    let mut diversity_ratio = None;
    if enable_fid {
        let real_items =
            load_real_validation_samples(dataset, num_classes, &eval_class_ids, real_samples);
        let mut real_feats_all: Vec<[f32; FEAT_DIM]> = Vec::with_capacity(real_items.len());
        let mut real_feats_by_class: Vec<Vec<[f32; FEAT_DIM]>> = vec![Vec::new(); num_classes];
        let mut real_correct = 0usize;

        const REAL_BATCH_SIZE: usize = 128;
        for chunk in real_items.chunks(REAL_BATCH_SIZE) {
            let labels: Vec<usize> = chunk.iter().map(|(c, _)| *c).collect();
            let imgs: Vec<Vec<f32>> = chunk.iter().map(|(_, p)| p.clone()).collect();
            let (probs_batch, feats_batch) =
                classify_batch_with_features(&cls_model, dataset, &imgs, &device);
            for (lbl, (probs, feat)) in labels
                .into_iter()
                .zip(probs_batch.into_iter().zip(feats_batch.into_iter()))
            {
                let pred = probs
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .map(|(idx, _)| idx)
                    .unwrap_or(0);
                if pred == lbl {
                    real_correct += 1;
                }
                real_feats_all.push(feat);
                real_feats_by_class[lbl].push(feat);
            }
        }

        let real_val_acc = if !real_items.is_empty() {
            (real_correct as f32 / real_items.len() as f32) * 100.0
        } else {
            0.0
        };
        println!(
            "  Real val Top-1 accuracy: {:5.1}% (n={})",
            real_val_acc,
            real_items.len()
        );

        let (fid, div) = compute_feature_fid_and_diversity(&real_feats_all, &gen_feats_all);
        feature_fid = Some(fid);
        diversity_ratio = Some(div);

        let mut per_class_records = Vec::new();
        let mut diag_sum = 0.0f64;
        for &c in &eval_class_ids {
            let df = compute_diag_frechet(&real_feats_by_class[c], &gen_feats_by_class[c]);
            diag_sum += df;
            per_class_records.push(serde_json::json!({
                "class": classes[c],
                "class_id": c,
                "cas_top1": (per_class_correct[c] as f32 / samples_per_class as f32) * 100.0,
                "cas_top3": (per_class_top3[c] as f32 / samples_per_class as f32) * 100.0,
                "mean_conf": (per_class_conf[c] / samples_per_class as f32) * 100.0,
                "diag_frechet": df,
                "real_count": real_feats_by_class[c].len(),
                "gen_count": gen_feats_by_class[c].len(),
            }));
        }
        let diag_macro = diag_sum / eval_class_ids.len().max(1) as f64;
        println!(
            "  96-D Feature-FID: {:6.2} | Diversity ratio: {:4.2} | Diag-Fréchet (macro): {:6.2}",
            fid, div, diag_macro
        );

        let mut by_df: Vec<(usize, f64, f32)> = eval_class_ids
            .iter()
            .map(|&c| {
                let df = compute_diag_frechet(&real_feats_by_class[c], &gen_feats_by_class[c]);
                let acc = (per_class_correct[c] as f32 / samples_per_class as f32) * 100.0;
                (c, df, acc)
            })
            .collect();
        by_df.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        let worst_df_str: Vec<String> = by_df
            .iter()
            .take(5)
            .map(|&(c, df, acc)| format!("'{}' (df={:.1}, CAS {:.0}%)", classes[c], df, acc))
            .collect();
        println!("  Worst 5 by Diag-Fréchet: {}", worst_df_str.join(", "));

        if let Some(path) = fid_json {
            if let Some(parent) = Path::new(path).parent() {
                fs::create_dir_all(parent).ok();
            }
            let payload = serde_json::json!({
                "dataset": dataset,
                "weights": gen_path.display().to_string(),
                "steps": steps,
                "schedule": schedule,
                "sampler": sampler,
                "prediction_type": prediction_type,
                "cfg_scale": cfg_scale,
                "seed": seed,
                "samples_per_class": samples_per_class,
                "real_count": real_items.len(),
                "real_val_top1_acc": real_val_acc,
                "cas_top1": top1_acc,
                "cas_top3": top3_acc,
                "mean_target_conf": mean_conf,
                "bg_haze": bg_haze,
                "fg_intensity": fg_sharpness,
                "feature_fid": fid,
                "diversity_ratio": div,
                "diag_frechet_macro": diag_macro,
                "elapsed_secs": elapsed_secs,
                "per_class": per_class_records,
            });
            fs::write(path, serde_json::to_string_pretty(&payload).unwrap())
                .expect("Failed writing fid json");
            println!("  Saved FID JSON -> {}", path);
        }
    }

    // Report weakest classes by CAS
    let mut class_stats: Vec<(usize, f32, f32)> = eval_class_ids
        .iter()
        .map(|&c| {
            let acc = (per_class_correct[c] as f32 / samples_per_class as f32) * 100.0;
            let conf = (per_class_conf[c] / samples_per_class as f32) * 100.0;
            (c, acc, conf)
        })
        .collect();
    class_stats.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap().then(a.2.partial_cmp(&b.2).unwrap()));

    let worst_str: Vec<String> = class_stats
        .iter()
        .take(5)
        .map(|&(c, acc, conf)| format!("'{}' ({:.0}%, conf {:.0}%)", classes[c], acc, conf))
        .collect();
    println!("  Weakest by CAS : {}", worst_str.join(", "));

    if !confusions.is_empty() {
        let mut conf_vec: Vec<((usize, usize), usize)> = confusions.into_iter().collect();
        conf_vec.sort_by(|a, b| b.1.cmp(&a.1));
        let top_conf_str: Vec<String> = conf_vec
            .iter()
            .take(4)
            .map(|&((src, dst), cnt)| format!("'{}'->'{}' ({}x)", classes[src], classes[dst], cnt))
            .collect();
        println!("  Top confusions : {}", top_conf_str.join(", "));
    }

    DatasetSummary {
        top1_acc,
        top3_acc,
        mean_conf,
        feature_fid,
        diversity_ratio,
        elapsed_secs,
    }
}

fn parse_arg<T: std::str::FromStr>(args: &[String], flag: &str, default: T) -> T {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse::<T>().ok())
        .unwrap_or(default)
}

fn parse_opt_arg(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let dataset = parse_arg(&args, "--dataset", "all".to_string());
    let samples_per_class = parse_arg(&args, "--samples", 12usize);
    let steps = parse_arg(&args, "--steps", 16usize);
    let schedule = parse_arg(&args, "--schedule", "2.0".to_string());
    let sampler = parse_arg(&args, "--sampler", "ddim".to_string());
    let prediction_type = parse_arg(&args, "--prediction-type", "velocity".to_string());
    let cfg_scale = parse_arg(&args, "--cfg", 4.0f32);
    let seed = parse_arg(&args, "--seed", 42u64);
    let use_release_gen = args.contains(&"--use-release-gen".to_string());
    let enable_fid = args.contains(&"--fid".to_string());
    let real_samples = parse_arg(&args, "--real-samples", 1000usize);
    let class_filter: Option<Vec<String>> = parse_opt_arg(&args, "--classes").map(|s| {
        s.split(',')
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .collect()
    });
    let dump_json = parse_opt_arg(&args, "--dump-json");
    let fid_json = parse_opt_arg(&args, "--fid-json");

    println!("==========================================================================================");
    println!(
        "Burn Generator Benchmark | steps={} | schedule={} | sampler={} | target={} | cfg={:.1} | seed={} | fid={}",
        steps, schedule, sampler, prediction_type, cfg_scale, seed, enable_fid
    );
    println!("==========================================================================================");

    let datasets: Vec<&str> = if dataset == "all" {
        vec!["mnist", "emnist", "quickdraw"]
    } else {
        vec![dataset.as_str()]
    };

    let mut summaries = Vec::new();
    for ds in datasets {
        summaries.push(evaluate_dataset(
            ds,
            samples_per_class,
            steps,
            &schedule,
            &sampler,
            &prediction_type,
            cfg_scale,
            seed,
            use_release_gen,
            class_filter.as_deref(),
            dump_json.as_deref(),
            enable_fid,
            real_samples,
            fid_json.as_deref(),
        ));
    }

    if summaries.len() > 1 {
        let avg_top1 = summaries.iter().map(|s| s.top1_acc).sum::<f32>() / summaries.len() as f32;
        let avg_top3 = summaries.iter().map(|s| s.top3_acc).sum::<f32>() / summaries.len() as f32;
        let avg_conf = summaries.iter().map(|s| s.mean_conf).sum::<f32>() / summaries.len() as f32;
        let total_time = summaries.iter().map(|s| s.elapsed_secs).sum::<f32>();
        let fid_str = if enable_fid {
            let fids: Vec<f64> = summaries.iter().filter_map(|s| s.feature_fid).collect();
            let divs: Vec<f64> = summaries.iter().filter_map(|s| s.diversity_ratio).collect();
            format!(
                " | FID: {:6.2} | Div: {:4.2}",
                fids.iter().sum::<f64>() / fids.len().max(1) as f64,
                divs.iter().sum::<f64>() / divs.len().max(1) as f64
            )
        } else {
            String::new()
        };
        println!("\n==========================================================================================");
        println!(
            "OVERALL MACRO-AVERAGE    | Top-1 CAS: {:5.1}% | Top-3 CAS: {:5.1}% | Mean Conf: {:5.1}%{} | Total: {:.1}s",
            avg_top1, avg_top3, avg_conf, fid_str, total_time
        );
        println!("==========================================================================================");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_features(n: usize, offset: f32) -> Vec<[f32; FEAT_DIM]> {
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let mut f = [0.0f32; FEAT_DIM];
            for d in 0..FEAT_DIM {
                let phase = (i as f32) * 0.37 + (d as f32) * 0.19;
                f[d] = phase.sin() * 1.5 + ((i * (d + 3)) as f32 * 0.11).cos() * 0.5 + offset;
            }
            out.push(f);
        }
        out
    }

    #[test]
    fn test_feature_fid_identity_is_zero() {
        let x = synthetic_features(64, 0.0);
        let (fid, div) = compute_feature_fid_and_diversity(&x, &x);
        assert!(fid < 1e-6, "Expected FID ~0 for identical sets, got {fid}");
        assert!((div - 1.0).abs() < 1e-6, "Expected diversity 1.0, got {div}");
    }

    #[test]
    fn test_feature_fid_mean_shift_matches_l2_sq() {
        let x = synthetic_features(64, 0.0);
        let delta = 0.5f32;
        let x_shifted = synthetic_features(64, delta);
        let expected = (FEAT_DIM as f64) * (delta as f64) * (delta as f64);
        let (fid, div) = compute_feature_fid_and_diversity(&x, &x_shifted);
        assert!(
            (fid - expected).abs() < 1e-3,
            "Expected FID {expected}, got {fid}"
        );
        assert!((div - 1.0).abs() < 1e-6, "Expected diversity 1.0, got {div}");
    }

    #[test]
    fn test_diag_frechet_analytical() {
        // Two samples each:
        // real dim 0: [0, 2] => mean=1, std=sqrt(2)
        // gen  dim 0: [2, 6] => mean=4, std=2*sqrt(2)
        // All other dims constant 0.
        let mut r0 = [0.0f32; FEAT_DIM];
        let mut r1 = [0.0f32; FEAT_DIM];
        let mut g0 = [0.0f32; FEAT_DIM];
        let mut g1 = [0.0f32; FEAT_DIM];
        r0[0] = 0.0;
        r1[0] = 2.0;
        g0[0] = 2.0;
        g1[0] = 6.0;
        let dist = compute_diag_frechet(&[r0, r1], &[g0, g1]);
        // (4 - 1)^2 + (2*sqrt(2) - sqrt(2))^2 = 9 + 2 = 11
        assert!((dist - 11.0).abs() < 1e-6, "Expected 11.0, got {dist}");
    }
}
