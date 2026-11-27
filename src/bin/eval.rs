use std::collections::HashMap;
use std::env;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::{
    backend::{Candle, NdArray},
    module::Module,
    nn::{
        conv::{Conv2d, Conv2dConfig},
        BatchNorm, BatchNormConfig, Dropout, DropoutConfig, Linear, LinearConfig, PaddingConfig2d,
    },
    prelude::*,
    record::{BinFileRecorder, FullPrecisionSettings, Recorder},
    tensor::activation::{relu, softmax},
};

type EvalBackend = Candle<f32, i64>;

use rust::{
    emnist::EMNIST_CLASSES,
    inference::generate_batch_from_noise,
    model::Model as GeneratorModel,
    quickdraw::QUICKDRAW_CLASSES,
};

// ============================================================================
// Self-contained Classifier Oracle (matches magikerwin/burn-drawing-classifier)
// ============================================================================

#[derive(Module, Debug)]
struct SeparableConv2d<B: Backend> {
    depthwise: Conv2d<B>,
    dw_bn: BatchNorm<B, 2>,
    pointwise: Conv2d<B>,
    pw_bn: BatchNorm<B, 2>,
}

impl<B: Backend> SeparableConv2d<B> {
    fn new(device: &B::Device, in_channels: usize, out_channels: usize, stride: [usize; 2]) -> Self {
        let depthwise = Conv2dConfig::new([in_channels, in_channels], [3, 3])
            .with_stride(stride)
            .with_padding(PaddingConfig2d::Explicit(1, 1))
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
    stem_bn: BatchNorm<B, 2>,
    conv1: SeparableConv2d<B>,
    proj1: Conv2d<B>,
    proj1_bn: BatchNorm<B, 2>,
    conv2: SeparableConv2d<B>,
    proj2: Conv2d<B>,
    proj2_bn: BatchNorm<B, 2>,
    conv3: SeparableConv2d<B>,
    dropout: Dropout,
    fc: Linear<B>,
}

impl<B: Backend> ClassifierModel<B> {
    fn new(device: &B::Device, num_classes: usize) -> Self {
        let stem_conv = Conv2dConfig::new([1, 24], [3, 3])
            .with_stride([1, 1])
            .with_padding(PaddingConfig2d::Explicit(1, 1))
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
        let fc = LinearConfig::new(96, num_classes).init(device);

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

    fn forward(&self, input: Tensor<B, 4>) -> Tensor<B, 2> {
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
        let batch = x.shape().dims[0];
        let x = self.dropout.forward(x.reshape([batch, 96]));
        self.fc.forward(x)
    }
}

// ============================================================================
// Evaluation Utilities
// ============================================================================

const CLASSIFIER_RELEASE_TAG: &str = "v1.3.0";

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

fn load_generator(
    dataset: &str,
    num_classes: usize,
    use_release_gen: bool,
    device: &<EvalBackend as Backend>::Device,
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

    let recorder = BinFileRecorder::<FullPrecisionSettings>::new();
    let record = recorder
        .load(gen_path.clone(), device)
        .unwrap_or_else(|e| panic!("Failed loading generator weights {:?}: {:?}", gen_path, e));
    let model = GeneratorModel::<EvalBackend>::new(device, num_classes).load_record(record);
    (model, gen_path)
}

fn load_classifier(
    dataset: &str,
    num_classes: usize,
    device: &<EvalBackend as Backend>::Device,
) -> ClassifierModel<EvalBackend> {
    let cached = PathBuf::from(format!("./target/eval_weights/classifier/{dataset}-model.bin"));
    let url = format!(
        "https://github.com/magikerwin/burn-drawing-classifier/releases/download/{CLASSIFIER_RELEASE_TAG}/{dataset}-model.bin"
    );
    ensure_weight_file(&cached, &url);

    let recorder = BinFileRecorder::<FullPrecisionSettings>::new();
    let record = recorder
        .load(cached.clone(), device)
        .unwrap_or_else(|e| panic!("Failed loading classifier weights {:?}: {:?}", cached, e));
    ClassifierModel::<EvalBackend>::new(device, num_classes).load_record(record)
}

/// Evaluates generated [0..255] pixels with the dataset-appropriate classifier scaling:
/// - MNIST & EMNIST classifiers expect [0.0..255.0]
/// - QuickDraw classifier expects [0.0..1.0]
fn classify_pixels(
    classifier: &ClassifierModel<EvalBackend>,
    dataset: &str,
    pixels_255: &[f32],
    device: &<EvalBackend as Backend>::Device,
) -> Vec<f32> {
    let normalize_to_one = dataset == "quickdraw";
    let mut input_arr = [0.0f32; 784];
    for (i, &val) in pixels_255.iter().enumerate() {
        input_arr[i] = if normalize_to_one { val / 255.0 } else { val };
    }
    let tensor = Tensor::<EvalBackend, 1>::from_floats(input_arr, device).reshape([1, 1, 28, 28]);
    let logits = classifier.forward(tensor);
    softmax(logits, 1)
        .into_data()
        .into_vec::<f32>()
        .expect("Failed reading classifier probabilities")
}

struct DatasetSummary {
    top1_acc: f32,
    top3_acc: f32,
    mean_conf: f32,
    elapsed_secs: f32,
}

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
) -> DatasetSummary {
    let device = <EvalBackend as Backend>::Device::default();
    let ndarray_device = <NdArray as Backend>::Device::default();
    let classes: Vec<String> = match dataset {
        "mnist" => (0..10).map(|i| i.to_string()).collect(),
        "emnist" => EMNIST_CLASSES.iter().map(|s| s.to_string()).collect(),
        "quickdraw" => QUICKDRAW_CLASSES.iter().map(|s| s.to_string()).collect(),
        other => panic!("Unsupported dataset: {}", other),
    };
    let num_classes = classes.len();

    let (gen_model, gen_path) = load_generator(dataset, num_classes, use_release_gen, &device);
    let cls_model = load_classifier(dataset, num_classes, &device);

    println!(
        "\n--- Evaluating [{}] | {} classes x {} samples = {} drawings | weights: {} ---",
        dataset.to_uppercase(),
        num_classes,
        samples_per_class,
        num_classes * samples_per_class,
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
    let mut per_class_conf = vec![0.0f32; num_classes];
    let mut confusions: HashMap<(usize, usize), usize> = HashMap::new();

    // Build deterministic initial noise tensors per (class_id, sample_idx)
    let mut jobs: Vec<(usize, Tensor<EvalBackend, 4>)> = Vec::with_capacity(num_classes * samples_per_class);
    for class_id in 0..num_classes {
        for sample_idx in 0..samples_per_class {
            let sample_seed = seed
                .wrapping_mul(1_000_003)
                .wrapping_add((class_id as u64) * 10_007)
                .wrapping_add(sample_idx as u64);
            NdArray::<f32>::seed(sample_seed);
            let noise_floats = Tensor::<NdArray, 4>::random(
                [1, 1, 28, 28],
                burn::tensor::Distribution::Normal(0.0, 1.0),
                &ndarray_device,
            )
            .into_data()
            .into_vec::<f32>()
            .unwrap();
            let x_init = Tensor::<EvalBackend, 1>::from_floats(noise_floats.as_slice(), &device)
                .reshape([1, 1, 28, 28]);
            jobs.push((class_id, x_init));
        }
    }

    const EVAL_BATCH_SIZE: usize = 64;
    for chunk in jobs.chunks(EVAL_BATCH_SIZE) {
        let batch_classes: Vec<usize> = chunk.iter().map(|(c, _)| *c).collect();
        let batch_x = Tensor::cat(chunk.iter().map(|(_, t)| t.clone()).collect(), 0);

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

        for (&class_id, final_pixels) in batch_classes.iter().zip(generated_batch.iter()) {
            for &px in final_pixels {
                if px < 64.0 {
                    bg_haze_sum += px;
                    bg_count += 1;
                } else if px > 128.0 {
                    fg_intensity_sum += px;
                    fg_count += 1;
                }
            }

            let probs = classify_pixels(&cls_model, dataset, final_pixels, &device);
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
            }

            total += 1;
        }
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

    // Report weakest classes
    let mut class_stats: Vec<(usize, f32, f32)> = (0..num_classes)
        .map(|c| {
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
    println!("  Weakest classes: {}", worst_str.join(", "));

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

fn main() {
    let args: Vec<String> = env::args().collect();
    let dataset = parse_arg(&args, "--dataset", "all".to_string());
    let samples_per_class = parse_arg(&args, "--samples", 12usize);
    let steps = parse_arg(&args, "--steps", 16usize);
    let schedule = parse_arg(&args, "--schedule", "0.5".to_string());
    let sampler = parse_arg(&args, "--sampler", "ddim".to_string());
    let prediction_type = parse_arg(&args, "--prediction-type", "velocity".to_string());
    let cfg_scale = parse_arg(&args, "--cfg", 3.0f32);
    let seed = parse_arg(&args, "--seed", 42u64);
    let use_release_gen = args.contains(&"--use-release-gen".to_string());

    println!("==========================================================================================");
    println!(
        "Burn Generator Benchmark | steps={} | schedule={} | sampler={} | target={} | cfg={:.1} | seed={}",
        steps, schedule, sampler, prediction_type, cfg_scale, seed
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
        ));
    }

    if summaries.len() > 1 {
        let avg_top1 = summaries.iter().map(|s| s.top1_acc).sum::<f32>() / summaries.len() as f32;
        let avg_top3 = summaries.iter().map(|s| s.top3_acc).sum::<f32>() / summaries.len() as f32;
        let avg_conf = summaries.iter().map(|s| s.mean_conf).sum::<f32>() / summaries.len() as f32;
        let total_time = summaries.iter().map(|s| s.elapsed_secs).sum::<f32>();
        println!("\n==========================================================================================");
        println!(
            "OVERALL MACRO-AVERAGE    | Top-1 CAS: {:5.1}% | Top-3 CAS: {:5.1}% | Mean Conf: {:5.1}% | Total: {:.1}s",
            avg_top1, avg_top3, avg_conf, total_time
        );
        println!("==========================================================================================");
    }
}
