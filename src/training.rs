use crate::{
    data::MnistBatcher,
    model::Model,
};
use burn::{
    data::{
        dataloader::batcher::Batcher,
        dataset::{vision::MnistItem, Dataset},
    },
    module::{AutodiffModule, ModuleMapper, ModuleVisitor, Param},
    nn::loss::{MseLoss, Reduction},
    optim::{AdamConfig, GradientsParams, Optimizer},
    prelude::*,
    record::{BinFileRecorder, CompactRecorder, FullPrecisionSettings, Recorder},
    tensor::backend::AutodiffBackend,
};
use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};
use serde::{Deserialize, Serialize};
use std::any::Any;
use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::time::Instant;

/// Configuration struct holding the training hyperparameters.
#[derive(Config, Debug)]
pub struct TrainingConfig {
    #[config(default = 5)]
    pub num_epochs: usize,
    #[config(default = 64)]
    pub batch_size: usize,
    #[config(default = 1)]
    pub num_workers: usize,
    #[config(default = 42)]
    pub seed: u64,
    pub optimizer: AdamConfig,
    #[config(default = 5e-4)]
    pub learning_rate: f64,
    #[config(default = "String::from(\"velocity\")")]
    pub prediction_type: String,
    #[config(default = 0.999)]
    pub ema_decay: f32,
    #[config(default = "String::from(\"mixed\")")]
    pub timestep_sampling: String,
}

/// Runtime execution controls kept separate from `TrainingConfig` so `config.json`
/// remains identical across multi-pass time-budgeted `--resume` runs in CI.
#[derive(Clone, Copy, Debug, Default)]
pub struct TrainRunOptions {
    pub resume: bool,
    pub max_minutes: Option<f64>,
}

/// Resumable training cursor persisted in `{artifact_dir}/checkpoint/state.json`.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct CheckpointState {
    pub epoch: usize,
    pub step_in_epoch: usize,
    pub global_step: usize,
    pub completed: bool,
}

/// Warmup-ramped EMA decay (`min(max_decay, (1 + step) / (10 + step))`),
/// discarding early random-initialization weights rapidly before settling at `max_decay`.
pub fn compute_ema_decay(max_decay: f32, global_step: usize) -> f32 {
    if max_decay <= 0.0 {
        return 0.0;
    }
    if max_decay >= 1.0 {
        return 1.0;
    }
    let warmup = (1.0 + global_step as f32) / (10.0 + global_step as f32);
    max_decay.min(warmup)
}

/// Updates shadow `ema` parameters toward `live` purely in backend tensor space
/// (`ema = decay * ema + (1 - decay) * live`) with zero `TensorData` copies or autodiff tracking.
pub fn update_ema_model<B: Backend>(
    ema: Model<B>,
    live: &Model<B>,
    max_decay: f32,
    global_step: usize,
) -> Model<B> {
    struct CollectLiveTensors {
        tensors: VecDeque<Box<dyn Any>>,
    }

    impl<B: Backend> ModuleVisitor<B> for CollectLiveTensors {
        fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
            self.tensors.push_back(Box::new(param.val()));
        }
    }

    struct ApplyEmaUpdate {
        live_tensors: VecDeque<Box<dyn Any>>,
        decay: f32,
    }

    impl<B: Backend> ModuleMapper<B> for ApplyEmaUpdate {
        fn map_float<const D: usize>(&mut self, param: Param<Tensor<B, D>>) -> Param<Tensor<B, D>> {
            let (id, ema_tensor, mapper) = param.consume();
            let live_box = self
                .live_tensors
                .pop_front()
                .expect("EMA and live model parameter counts diverged");
            let live_tensor = *live_box
                .downcast::<Tensor<B, D>>()
                .expect("EMA and live model parameter ranks diverged");
            debug_assert_eq!(ema_tensor.dims(), live_tensor.dims());
            let updated =
                ema_tensor.mul_scalar(self.decay) + live_tensor.mul_scalar(1.0 - self.decay);
            Param::from_mapped_value(id, updated, mapper)
        }
    }

    let mut collector = CollectLiveTensors {
        tensors: VecDeque::new(),
    };
    live.visit(&mut collector);

    let decay = compute_ema_decay(max_decay, global_step);
    let mut updater = ApplyEmaUpdate {
        live_tensors: collector.tensors,
        decay,
    };
    let updated_ema = ema.map(&mut updater);
    assert!(
        updater.live_tensors.is_empty(),
        "Live model had leftover parameters not present in EMA model"
    );
    updated_ema
}

/// Analytical linear-warmup (`5%` of total steps, clamped `10..=1000`) + cosine decay to `5%` peak LR.
pub fn compute_lr(global_step: usize, total_steps: usize, peak_lr: f64) -> f64 {
    if total_steps <= 1 {
        return peak_lr;
    }
    let warmup_steps = if total_steps >= 20 {
        (total_steps / 20).clamp(10, 1000)
    } else {
        (total_steps / 2).max(1)
    };
    let min_lr = peak_lr * 0.05;
    if global_step < warmup_steps {
        let alpha = (global_step + 1) as f64 / warmup_steps as f64;
        peak_lr * (0.1 + 0.9 * alpha)
    } else {
        let progress = ((global_step - warmup_steps) as f64
            / (total_steps - warmup_steps).max(1) as f64)
            .clamp(0.0, 1.0);
        min_lr + 0.5 * (peak_lr - min_lr) * (1.0 + (std::f64::consts::PI * progress).cos())
    }
}

fn save_artifacts_and_checkpoint<B, O>(
    artifact_dir: &str,
    live_model: &Model<B>,
    ema_model: &Model<B::InnerBackend>,
    optim: &O,
    state: &CheckpointState,
) where
    B: AutodiffBackend,
    O: Optimizer<Model<B>, B>,
{
    let ckpt_dir = format!("{artifact_dir}/checkpoint");
    std::fs::create_dir_all(&ckpt_dir).expect("Failed to create checkpoint directory");

    let fp32_bin = BinFileRecorder::<FullPrecisionSettings>::new();
    let compact_mpk = CompactRecorder::new();

    // Always export the shadow EMA weights as the primary inference model (.bin + .mpk)
    ema_model
        .clone()
        .save_file(format!("{artifact_dir}/model"), &fp32_bin)
        .expect("Failed saving EMA model.bin");
    ema_model
        .clone()
        .save_file(format!("{artifact_dir}/model"), &compact_mpk)
        .expect("Failed saving EMA model.mpk");

    // Persist full FP32 live weights, shadow EMA weights, and Adam moments for exact --resume
    live_model
        .clone()
        .save_file(format!("{ckpt_dir}/live_model"), &fp32_bin)
        .expect("Failed saving checkpoint live_model.bin");
    ema_model
        .clone()
        .save_file(format!("{ckpt_dir}/ema_model"), &fp32_bin)
        .expect("Failed saving checkpoint ema_model.bin");
    Recorder::<B>::record(
        &fp32_bin,
        optim.to_record(),
        PathBuf::from(format!("{ckpt_dir}/optim")),
    )
    .expect("Failed saving checkpoint optim.bin");

    let state_tmp = format!("{ckpt_dir}/state.json.tmp");
    let state_final = format!("{ckpt_dir}/state.json");
    let state_json = serde_json::to_string_pretty(state).expect("Failed serializing CheckpointState");
    std::fs::write(&state_tmp, state_json).expect("Failed writing state.json.tmp");
    std::fs::rename(&state_tmp, &state_final).expect("Failed renaming state.json");
}

fn evaluate_ema_validation_loss<B, D>(
    ema_model: &Model<B>,
    valid_dataset: &D,
    batcher_valid: &MnistBatcher,
    batch_size: usize,
    device: &B::Device,
) -> f32
where
    B: Backend,
    D: Dataset<MnistItem>,
{
    let valid_len = valid_dataset.len();
    if valid_len == 0 {
        return 0.0;
    }

    let mut total_loss = 0.0f64;
    let mut total_items = 0usize;
    let mut start = 0usize;
    while start < valid_len {
        let end = (start + batch_size).min(valid_len);
        let mut items = Vec::with_capacity(end - start);
        for idx in start..end {
            if let Some(item) = valid_dataset.get(idx) {
                items.push(item);
            }
        }
        start = end;
        if items.is_empty() {
            continue;
        }
        let n = items.len();
        let batch = <MnistBatcher as Batcher<B, _, _>>::batch(batcher_valid, items, device);
        let output = ema_model
            .unet
            .forward(batch.corrupted_images, batch.timesteps, batch.targets);
        let loss = MseLoss::new().forward(output, batch.target, Reduction::Auto);
        let loss_val = loss
            .into_data()
            .into_vec::<f32>()
            .expect("Failed reading validation loss")[0] as f64;
        total_loss += loss_val * n as f64;
        total_items += n;
    }

    if total_items == 0 {
        0.0
    } else {
        (total_loss / total_items as f64) as f32
    }
}

/// Orchestrates the training pipeline with default options (fresh run, no time limit).
#[allow(dead_code)]
pub fn train<B: AutodiffBackend, D1, D2>(
    artifact_dir: &str,
    config: TrainingConfig,
    device: B::Device,
    train_dataset: D1,
    valid_dataset: D2,
    num_classes: usize,
    allow_horizontal_flip: bool,
) where
    D1: Dataset<MnistItem> + 'static,
    D2: Dataset<MnistItem> + 'static,
{
    train_with_options::<B, D1, D2>(
        artifact_dir,
        config,
        device,
        train_dataset,
        valid_dataset,
        num_classes,
        allow_horizontal_flip,
        TrainRunOptions::default(),
    );
}

/// Orchestrates training with shadow EMA weights and optional mid-epoch checkpoint resume / time budget.
#[allow(clippy::too_many_arguments)]
pub fn train_with_options<B: AutodiffBackend, D1, D2>(
    artifact_dir: &str,
    config: TrainingConfig,
    device: B::Device,
    train_dataset: D1,
    valid_dataset: D2,
    num_classes: usize,
    allow_horizontal_flip: bool,
    options: TrainRunOptions,
) where
    D1: Dataset<MnistItem> + 'static,
    D2: Dataset<MnistItem> + 'static,
{
    let config_path = format!("{artifact_dir}/config.json");
    if Path::new(&config_path).exists() {
        if let Ok(existing_content) = std::fs::read_to_string(&config_path) {
            if let Ok(new_content) = serde_json::to_string_pretty(&config) {
                if existing_content.trim() != new_content.trim() {
                    println!("\n==========================================================================");
                    println!("WARNING: Training configuration or model architecture mismatch detected!");
                    println!("Existing checkpoints in '{}' may be incompatible.", artifact_dir);
                    println!("Please delete this directory to start a clean training session:");
                    println!("  rm -rf {}", artifact_dir);
                    println!("==========================================================================\n");
                    panic!("Configuration mismatch. Clear the artifact directory to continue.");
                }
            }
        }
    }

    std::fs::create_dir_all(artifact_dir).ok();
    config.save(&config_path).expect("Save config failed");

    let train_len = train_dataset.len();
    assert!(train_len > 0, "Training dataset must not be empty");
    let steps_per_epoch = (train_len + config.batch_size - 1) / config.batch_size;
    let total_steps = steps_per_epoch * config.num_epochs;

    let inner_device: burn::tensor::Device<B::InnerBackend> = device.clone();
    let fp32_bin = BinFileRecorder::<FullPrecisionSettings>::new();
    let state_path = format!("{artifact_dir}/checkpoint/state.json");

    let (mut model, mut ema_model, mut optim, start_state) =
        if options.resume && Path::new(&state_path).exists() {
            let state_raw =
                std::fs::read_to_string(&state_path).expect("Failed reading checkpoint state.json");
            let state: CheckpointState =
                serde_json::from_str(&state_raw).expect("Failed parsing checkpoint state.json");

            if state.completed || state.epoch >= config.num_epochs {
                println!(
                    "[Resume] Training already completed at epoch {}/{} (global_step={}). Skipping.",
                    state.epoch, config.num_epochs, state.global_step
                );
                return;
            }

            B::seed(
                &device,
                config
                    .seed
                    .wrapping_add((state.global_step as u64).wrapping_mul(0x517C_C1B7_2722_0A95)),
            );

            let live_loaded = Model::<B>::new(&device, num_classes)
                .load_file(
                    format!("{artifact_dir}/checkpoint/live_model"),
                    &fp32_bin,
                    &device,
                )
                .expect("Failed loading checkpoint live_model.bin");
            let ema_loaded = Model::<B::InnerBackend>::new(&inner_device, num_classes)
                .load_file(
                    format!("{artifact_dir}/checkpoint/ema_model"),
                    &fp32_bin,
                    &inner_device,
                )
                .expect("Failed loading checkpoint ema_model.bin");
            let optim_record = Recorder::<B>::load(
                &fp32_bin,
                PathBuf::from(format!("{artifact_dir}/checkpoint/optim")),
                &device,
            )
            .expect("Failed loading checkpoint optim.bin");
            let optim_loaded = config.optimizer.init::<B, Model<B>>().load_record(optim_record);

            println!(
                "[Resume] Restored checkpoint at epoch {}/{}, step {}/{} (global_step={}/{})",
                state.epoch + 1,
                config.num_epochs,
                state.step_in_epoch,
                steps_per_epoch,
                state.global_step,
                total_steps
            );
            (live_loaded, ema_loaded, optim_loaded, state)
        } else {
            B::seed(&device, config.seed);
            let live_init = Model::<B>::new(&device, num_classes);
            let ema_init = live_init.valid();
            let optim_init = config.optimizer.init::<B, Model<B>>();
            let init_state = CheckpointState {
                epoch: 0,
                step_in_epoch: 0,
                global_step: 0,
                completed: false,
            };
            (live_init, ema_init, optim_init, init_state)
        };

    println!(
        "Training Efficient U-Net v2 ({} params) | target={} | t_sampling={} | batch_size={} | peak_lr={:.5} | ema_decay={:.4} | total_steps={} ({} steps/epoch x {} epochs)",
        ema_model.num_params(),
        config.prediction_type,
        config.timestep_sampling,
        config.batch_size,
        config.learning_rate,
        config.ema_decay,
        total_steps,
        steps_per_epoch,
        config.num_epochs
    );

    let batcher_train = MnistBatcher::new(
        true,
        allow_horizontal_flip,
        config.prediction_type.clone(),
        num_classes,
    )
    .with_timestep_sampling(config.timestep_sampling.clone());
    let batcher_valid = MnistBatcher::new(
        false,
        false,
        config.prediction_type.clone(),
        num_classes,
    );

    let run_start = Instant::now();
    let mut global_step = start_state.global_step;

    for epoch in start_state.epoch..config.num_epochs {
        let epoch_start = Instant::now();
        let start_step = if epoch == start_state.epoch {
            start_state.step_in_epoch
        } else {
            0
        };

        // Deterministic per-epoch shuffle enables 0 ms fast-forward on mid-epoch --resume
        let mut indices: Vec<usize> = (0..train_len).collect();
        let mut epoch_rng = StdRng::seed_from_u64(
            config.seed ^ (epoch as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
        );
        indices.shuffle(&mut epoch_rng);

        let mut running_loss = 0.0f64;
        let mut running_steps = 0usize;
        let mut running_samples = 0usize;
        let mut log_window_start = Instant::now();
        let mut log_window_samples = 0usize;

        for step_idx in start_step..steps_per_epoch {
            let chunk_start = step_idx * config.batch_size;
            let chunk_end = (chunk_start + config.batch_size).min(train_len);
            let mut items = Vec::with_capacity(chunk_end - chunk_start);
            for &dataset_idx in &indices[chunk_start..chunk_end] {
                if let Some(item) = train_dataset.get(dataset_idx) {
                    items.push(item);
                }
            }
            if items.is_empty() {
                continue;
            }
            let batch_n = items.len();
            let lr = compute_lr(global_step, total_steps, config.learning_rate);

            let batch = <MnistBatcher as Batcher<B, _, _>>::batch(&batcher_train, items, &device);
            let output = model
                .unet
                .forward(batch.corrupted_images, batch.timesteps, batch.targets);
            let loss = MseLoss::new().forward(output, batch.target, Reduction::Auto);
            let loss_val = loss
                .clone()
                .into_data()
                .into_vec::<f32>()
                .expect("Failed reading training loss")[0] as f64;

            let grads = GradientsParams::from_grads(loss.backward(), &model);
            model = optim.step(lr, model, grads);

            let live_valid = model.valid();
            ema_model = update_ema_model(ema_model, &live_valid, config.ema_decay, global_step);

            global_step += 1;
            running_loss += loss_val;
            running_steps += 1;
            running_samples += batch_n;
            log_window_samples += batch_n;

            if (step_idx + 1) % 50 == 0 || step_idx + 1 == steps_per_epoch {
                let win_secs = log_window_start.elapsed().as_secs_f64().max(1e-6);
                let sps = log_window_samples as f64 / win_secs;
                println!(
                    "  [Epoch {:>2}/{:>2} | Step {:>4}/{:>4}] loss={:.5} | lr={:.6} | ema_d={:.4} | {:>5.1} samples/s | elapsed={:.1}s",
                    epoch + 1,
                    config.num_epochs,
                    step_idx + 1,
                    steps_per_epoch,
                    running_loss / running_steps.max(1) as f64,
                    lr,
                    compute_ema_decay(config.ema_decay, global_step.saturating_sub(1)),
                    sps,
                    run_start.elapsed().as_secs_f64()
                );
                log_window_start = Instant::now();
                log_window_samples = 0;
            }

            if let Some(max_min) = options.max_minutes {
                let elapsed_min = run_start.elapsed().as_secs_f64() / 60.0;
                let has_more_work =
                    (step_idx + 1 < steps_per_epoch) || (epoch + 1 < config.num_epochs);
                if elapsed_min >= max_min && has_more_work {
                    let (next_epoch, next_step) = if step_idx + 1 < steps_per_epoch {
                        (epoch, step_idx + 1)
                    } else {
                        (epoch + 1, 0)
                    };
                    let ckpt_state = CheckpointState {
                        epoch: next_epoch,
                        step_in_epoch: next_step,
                        global_step,
                        completed: false,
                    };
                    save_artifacts_and_checkpoint(
                        artifact_dir,
                        &model,
                        &ema_model,
                        &optim,
                        &ckpt_state,
                    );
                    println!(
                        "[Checkpoint] Time budget {:.2}m reached (elapsed {:.2}m) at epoch {}/{}, step {}/{} (global_step={}/{}). Saved resumable state to {}/checkpoint",
                        max_min,
                        elapsed_min,
                        epoch + 1,
                        config.num_epochs,
                        step_idx + 1,
                        steps_per_epoch,
                        global_step,
                        total_steps,
                        artifact_dir
                    );
                    return;
                }
            }
        }

        let val_loss = evaluate_ema_validation_loss::<B::InnerBackend, D2>(
            &ema_model,
            &valid_dataset,
            &batcher_valid,
            config.batch_size,
            &inner_device,
        );
        let epoch_secs = epoch_start.elapsed().as_secs_f64().max(1e-6);
        let epoch_sps = running_samples as f64 / epoch_secs;
        let is_final_epoch = epoch + 1 == config.num_epochs;
        let ckpt_state = CheckpointState {
            epoch: epoch + 1,
            step_in_epoch: 0,
            global_step,
            completed: is_final_epoch,
        };
        save_artifacts_and_checkpoint(artifact_dir, &model, &ema_model, &optim, &ckpt_state);

        println!(
            "[Epoch {:>2}/{:>2} Complete] train_loss={:.5} | ema_val_loss={:.5} | {:.1} samples/s | epoch_time={:.1}s | saved {}",
            epoch + 1,
            config.num_epochs,
            running_loss / running_steps.max(1) as f64,
            val_loss,
            epoch_sps,
            epoch_secs,
            artifact_dir
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::{Autodiff, Flex};
    use burn::data::dataset::InMemDataset;

    #[test]
    fn test_train() {
        let artifact_dir = "./target/test-mnist-model";
        std::fs::remove_dir_all(artifact_dir).ok();
        type TestBackend = Autodiff<Flex>;
        let device = Default::default();

        let item1 = MnistItem {
            image: [[0.0; 28]; 28],
            label: 3,
        };
        let item2 = MnistItem {
            image: [[1.0; 28]; 28],
            label: 7,
        };
        let train_dataset = InMemDataset::new(vec![item1.clone(), item2.clone()]);
        let valid_dataset = InMemDataset::new(vec![item1, item2]);

        let mut config = TrainingConfig::new(AdamConfig::new());
        config.num_epochs = 1;
        config.batch_size = 2;
        config.num_workers = 1;

        train::<TestBackend, _, _>(
            artifact_dir,
            config,
            device,
            train_dataset,
            valid_dataset,
            10,
            false,
        );

        assert!(Path::new(&format!("{artifact_dir}/model.mpk")).exists());
        assert!(Path::new(&format!("{artifact_dir}/model.bin")).exists());
        assert!(Path::new(&format!("{artifact_dir}/checkpoint/state.json")).exists());

        std::fs::remove_dir_all(artifact_dir).ok();
    }

    #[test]
    fn test_ema_update_interpolates_weights() {
        struct FlattenParams(Vec<f32>);
        impl<B: Backend> ModuleVisitor<B> for FlattenParams {
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<B, D>>) {
                if self.0.len() < 128 {
                    let vals = param.val().into_data().into_vec::<f32>().unwrap();
                    self.0.extend(vals.into_iter().take(128 - self.0.len()));
                }
            }
        }

        let device = burn::tensor::Device::<Flex>::default();
        Flex::seed(&device, 7);
        let ema = Model::<Flex>::new(&device, 4);
        Flex::seed(&device, 99);
        let live = Model::<Flex>::new(&device, 4);

        let mut ema_v = FlattenParams(Vec::new());
        ema.visit(&mut ema_v);
        let mut live_v = FlattenParams(Vec::new());
        live.visit(&mut live_v);

        // At step 0, warmup decay = min(0.999, 1/10) = 0.1
        let d0 = compute_ema_decay(0.999, 0);
        assert!((d0 - 0.1).abs() < 1e-6);

        let updated = update_ema_model(ema, &live, 0.999, 0);
        let mut upd_v = FlattenParams(Vec::new());
        updated.visit(&mut upd_v);

        for i in 0..ema_v.0.len() {
            let expected = d0 * ema_v.0[i] + (1.0 - d0) * live_v.0[i];
            assert!(
                (upd_v.0[i] - expected).abs() < 1e-5,
                "EMA mismatch at {i}: got {}, expected {expected}",
                upd_v.0[i]
            );
        }
    }

    #[test]
    fn test_train_checkpoint_and_resume() {
        let artifact_dir = "./target/test-resume-model";
        std::fs::remove_dir_all(artifact_dir).ok();
        type TestBackend = Autodiff<Flex>;
        let device = Default::default();

        let items: Vec<MnistItem> = (0..4)
            .map(|i| MnistItem {
                image: [[(i as f32) * 60.0; 28]; 28],
                label: (i % 3) as u8,
            })
            .collect();

        let mut config = TrainingConfig::new(AdamConfig::new());
        config.num_epochs = 2;
        config.batch_size = 2; // 2 steps/epoch -> 4 total steps

        // Pass 1: max_minutes = 0.0 triggers immediate checkpoint after step 1
        train_with_options::<TestBackend, _, _>(
            artifact_dir,
            config.clone(),
            device,
            InMemDataset::new(items.clone()),
            InMemDataset::new(items.clone()),
            3,
            false,
            TrainRunOptions {
                resume: false,
                max_minutes: Some(0.0),
            },
        );

        let state1: CheckpointState = serde_json::from_str(
            &std::fs::read_to_string(format!("{artifact_dir}/checkpoint/state.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            state1,
            CheckpointState {
                epoch: 0,
                step_in_epoch: 1,
                global_step: 1,
                completed: false,
            }
        );

        // Pass 2: resume to completion (remaining 3 steps across epoch 0 & epoch 1)
        train_with_options::<TestBackend, _, _>(
            artifact_dir,
            config.clone(),
            device,
            InMemDataset::new(items.clone()),
            InMemDataset::new(items),
            3,
            false,
            TrainRunOptions {
                resume: true,
                max_minutes: None,
            },
        );

        let state2: CheckpointState = serde_json::from_str(
            &std::fs::read_to_string(format!("{artifact_dir}/checkpoint/state.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            state2,
            CheckpointState {
                epoch: 2,
                step_in_epoch: 0,
                global_step: 4,
                completed: true,
            }
        );
        assert!(Path::new(&format!("{artifact_dir}/model.bin")).exists());

        std::fs::remove_dir_all(artifact_dir).ok();
    }
}
