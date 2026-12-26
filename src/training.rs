use burn::lr_scheduler::cosine::CosineAnnealingLrSchedulerConfig;
use crate::{
    data::{MnistBatch, MnistBatcher},
    model::Model,
};
use burn::{
    data::{
        dataloader::DataLoaderBuilder,
        dataset::Dataset,
    },
    nn::loss::{MseLoss, Reduction},
    optim::AdamConfig,
    prelude::*,
    record::{CompactRecorder, BinFileRecorder, FullPrecisionSettings},
    tensor::backend::AutodiffBackend,
    train::{
        metric::{LossMetric, LearningRateMetric},
        ExecutionStrategy, InferenceStep, Learner, RegressionOutput, SupervisedTraining,
        TrainOutput, TrainStep, TrainingStrategy,
    },
};

/// Local newtype around `model_shared::Model` to satisfy Rust's orphan rule
/// for Burn 0.21's `TrainStep` and `InferenceStep` traits.
/// Always unwrap `.inner` before saving so weights match `Model<B>` directly.
#[derive(Module, Debug)]
struct TrainableModel<B: Backend> {
    inner: Model<B>,
}

/// Configuration struct holding the training hyperparameters.
#[derive(Config, Debug)]
pub struct TrainingConfig {
    #[config(default = 5)]
    pub num_epochs: usize,      // Number of epochs to train for
    #[config(default = 32)]
    pub batch_size: usize,      // Number of samples in each batch
    #[config(default = 1)]
    pub num_workers: usize,     // Number of parallel threads used for data loading
    #[config(default = 42)]
    pub seed: u64,              // Seed for random number generators (reproducibility)
    pub optimizer: AdamConfig,  // Optimizer configuration (e.g. learning rate, betas)
    #[config(default = 2e-4)]
    pub learning_rate: f64,     // Static learning rate for training
    #[config(default = "String::from(\"noise\")")]
    pub prediction_type: String, // Target type ("noise" or "velocity")
}

/// Orchestrates the training pipeline. Decoupled from specific datasets using generic types.
pub fn train<B: AutodiffBackend, D1, D2>(
    artifact_dir: &str,
    config: TrainingConfig,
    device: B::Device,
    train_dataset: D1,
    valid_dataset: D2,
    num_classes: usize,
    allow_horizontal_flip: bool,
) where
    D1: Dataset<burn::data::dataset::vision::MnistItem> + 'static,
    D2: Dataset<burn::data::dataset::vision::MnistItem> + 'static,
{
    let config_path = format!("{artifact_dir}/config.json");
    if std::path::Path::new(&config_path).exists() {
        if let Ok(existing_content) = std::fs::read_to_string(&config_path) {
            if let Ok(new_content) = serde_json::to_string(&config) {
                if existing_content != new_content {
                    println!("\n==========================================================================");
                    println!("WARNING: Training configuration or model architecture mismatch detected!");
                    println!("Existing checkpoints in '{}' may be incompatible.", artifact_dir);
                    println!("Please delete this directory to start a clean training session:");
                    println!("  Remove-Item -Recurse -Force {} (Windows PowerShell)", artifact_dir);
                    println!("  rm -rf {} (Linux / macOS)", artifact_dir);
                    println!("==========================================================================\n");
                    panic!("Configuration mismatch. Clear the artifact directory to continue.");
                }
            }
        }
    }

    std::fs::create_dir_all(artifact_dir).ok();
    config.save(&config_path).expect("Save config failed");

    // Set the backend random seed for reproducible initialization and shuffling
    B::seed(&device, config.seed);

    // Initialize the batcher for training data, passing target type and num_classes
    let batcher_train = MnistBatcher::new(true, allow_horizontal_flip, config.prediction_type.clone(), num_classes);
    
    // Initialize the batcher for validation data, passing target type and num_classes
    let batcher_valid = MnistBatcher::new(false, false, config.prediction_type.clone(), num_classes);

    // Configure the Cosine Annealing Learning Rate Scheduler
    let steps_per_epoch = (train_dataset.len() + config.batch_size - 1) / config.batch_size;
    let total_steps = steps_per_epoch * config.num_epochs;
    println!("Total training steps: {} ({} steps/epoch across {} epochs)", total_steps, steps_per_epoch, config.num_epochs);

    let lr_scheduler = CosineAnnealingLrSchedulerConfig::new(
        config.learning_rate,
        total_steps,
    )
    .init()
    .unwrap();

    // Build the training DataLoader
    let dataloader_train = DataLoaderBuilder::new(batcher_train)
        .batch_size(config.batch_size)
        .shuffle(config.seed)
        .num_workers(config.num_workers)
        .set_device(device.clone())
        .build(train_dataset);

    // Build the validation DataLoader
    let dataloader_valid = DataLoaderBuilder::new(batcher_valid)
        .batch_size(config.batch_size)
        .shuffle(config.seed)
        .num_workers(config.num_workers)
        .set_device(device.clone())
        .build(valid_dataset);

    // Configure and launch supervised training
    let training = SupervisedTraining::new(artifact_dir, dataloader_train, dataloader_valid)
        .metric_train_numeric(LossMetric::new())          // Track training loss
        .metric_valid_numeric(LossMetric::new())          // Track validation loss
        .metric_train_numeric(LearningRateMetric::new())  // Track learning rate during training
        .with_file_checkpointer(CompactRecorder::new())   // Save training checkpointers on disk
        .with_training_strategy(TrainingStrategy::Default(ExecutionStrategy::SingleDevice(
            device.clone(),
        )))
        .num_epochs(config.num_epochs);

    let result = training.launch(Learner::new(
        TrainableModel {
            inner: Model::<B>::new(&device, num_classes),
        },
        config.optimizer.init(), // Initialize the optimizer state
        lr_scheduler,            // Cosine learning rate scheduler
    ));
    let model_trained = result.model.inner;

    // Save the final trained model parameters (weights and biases) to disk
    model_trained
        .clone()
        .save_file(format!("{artifact_dir}/model"), &CompactRecorder::new())
        .expect("Model saving failed");

    model_trained
        .save_file(format!("{artifact_dir}/model"), &BinFileRecorder::<FullPrecisionSettings>::new())
        .expect("Model saving with BinFileRecorder failed");
}

/// Implement the TrainStep trait for TrainableModel to specify a single training iteration.
impl<B: AutodiffBackend> TrainStep for TrainableModel<B> {
    type Input = MnistBatch<B>;
    type Output = RegressionOutput<B>;

    fn step(&self, batch: MnistBatch<B>) -> TrainOutput<RegressionOutput<B>> {
        let output = self.inner.unet.forward(
            batch.corrupted_images,
            batch.timesteps,
            batch.targets,
        );
        let loss = MseLoss::new().forward(
            output.clone(),
            batch.target.clone(),
            Reduction::Auto,
        );

        TrainOutput::new(
            self,
            loss.backward(),
            RegressionOutput::new(
                loss,
                output.flatten(1, 3),
                batch.target.flatten(1, 3),
            ),
        )
    }
}

/// Implement the InferenceStep trait for TrainableModel to evaluate validation data.
impl<B: Backend> InferenceStep for TrainableModel<B> {
    type Input = MnistBatch<B>;
    type Output = RegressionOutput<B>;

    fn step(&self, batch: MnistBatch<B>) -> RegressionOutput<B> {
        let output = self.inner.unet.forward(
            batch.corrupted_images,
            batch.timesteps,
            batch.targets,
        );
        let loss = MseLoss::new().forward(
            output.clone(),
            batch.target.clone(),
            Reduction::Auto,
        );

        RegressionOutput::new(
            loss,
            output.flatten(1, 3),
            batch.target.flatten(1, 3),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::{Autodiff, Flex};
    use burn::data::dataset::{vision::MnistItem, InMemDataset};

    #[test]
    fn test_train() {
        let artifact_dir = "./target/test-mnist-model";
        std::fs::remove_dir_all(artifact_dir).ok(); // Clean up any leftovers from previous aborted runs
        type TestBackend = Autodiff<Flex>;
        let device = Default::default();

        // 1. Create a tiny mock dataset in memory (2 items)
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

        // 2. Configure training for 1 epoch, batch size 2, 1 worker thread
        let mut config = TrainingConfig::new(AdamConfig::new());
        config.num_epochs = 1;
        config.batch_size = 2;
        config.num_workers = 1;

        // 3. Dry-run training on the mock dataset (will finish instantly)
        train::<TestBackend, _, _>(artifact_dir, config, device, train_dataset, valid_dataset, 10, false);

        // 4. Verify that parameters were successfully optimized and saved
        assert!(std::path::Path::new(&format!("{artifact_dir}/model.mpk")).exists() 
            || std::path::Path::new(&format!("{artifact_dir}/model.bin")).exists()
            || std::path::Path::new(&format!("{artifact_dir}/model")).exists());

        // 5. Clean up test outputs
        std::fs::remove_dir_all(artifact_dir).ok();
    }
}
