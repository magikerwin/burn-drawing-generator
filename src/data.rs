use burn::{
    data::{dataloader::batcher::Batcher, dataset::vision::MnistItem},
    prelude::*,
};
use rand::Rng;
use model_shared::DDIMScheduler;

// Clone is required by the DataLoader to send copies of the batcher to multiple worker threads.
#[derive(Clone)]
pub struct MnistBatcher {
    is_training: bool,
    allow_flip: bool,
    scheduler: std::sync::Arc<DDIMScheduler>,
    prediction_type: String, // "noise" (DDPM) or "velocity" (Flow Matching)
    timestep_sampling: String, // "mixed" (75% logit-normal + 25% uniform), "uniform", or "logit-normal"
    num_classes: usize,
}

impl MnistBatcher {
    pub fn new(is_training: bool, allow_flip: bool, prediction_type: String, num_classes: usize) -> Self {
        // Standard 1000-step linear schedule for training
        let scheduler = std::sync::Arc::new(DDIMScheduler::new(1000, 1e-4, 0.02));
        Self {
            is_training,
            allow_flip,
            scheduler,
            prediction_type,
            timestep_sampling: "mixed".to_string(),
            num_classes,
        }
    }

    pub fn with_timestep_sampling(mut self, timestep_sampling: String) -> Self {
        self.timestep_sampling = timestep_sampling;
        self
    }
}

#[derive(Clone, Debug)]
pub struct MnistBatch<B: Backend> {
    pub corrupted_images: Tensor<B, 4>,
    pub targets: Tensor<B, 1, Int>,
    pub timesteps: Tensor<B, 1>,
    pub target: Tensor<B, 4>, // Holds the learning target: noise (DDPM) or velocity (Flow Matching)
}

impl<B: Backend> Batcher<B, MnistItem, MnistBatch<B>> for MnistBatcher {
    fn batch(&self, items: Vec<MnistItem>, device: &B::Device) -> MnistBatch<B> {
        let mut rng = rand::thread_rng();
        let batch_size = items.len();

        // 1. Process clean images and normalize to [-1.0, 1.0]
        let clean_images = items
            .iter()
            .map(|item| {
                let img = if self.is_training {
                    // Continuous sub-pixel shift between -2.0 and +2.0 pixels
                    let dx: f32 = rng.gen_range(-2.0..=2.0);
                    let dy: f32 = rng.gen_range(-2.0..=2.0);
                    // Continuous scale between 0.9 and 1.1
                    let scale: f32 = rng.gen_range(0.9..=1.1);
                    // 50% probability of horizontal flip (if allowed)
                    let flip_h = self.allow_flip && rng.gen_bool(0.5);

                    augment_image(&item.image, dx, dy, scale, flip_h)
                } else {
                    item.image
                };

                // Determine max pixel to check range ([0..1] vs [0..255])
                let max_pixel = img.iter().flat_map(|row| row.iter()).fold(0.0f32, |m, &x| m.max(x));
                let mut img_normalized = [[0.0f32; 28]; 28];
                for y in 0..28 {
                    for x in 0..28 {
                        let val = img[y][x];
                        img_normalized[y][x] = if max_pixel > 1.0 {
                            (val / 127.5) - 1.0
                        } else {
                            (val * 2.0) - 1.0
                        };
                    }
                }
                img_normalized
            })
            .map(|img| TensorData::from(img))
            .map(|data| Tensor::<B, 2>::from_data(data, device))
            .map(|tensor| tensor.reshape([1, 1, 28, 28]))
            .collect::<Vec<_>>();

        let clean_images = Tensor::cat(clean_images, 0); // [B, 1, 28, 28]

        // 2. Generate target class labels
        let targets = items
            .iter()
            .map(|item| {
                let mut label = item.label as usize;
                // Classifier-free guidance training: randomly drop the class conditioning (15% drop rate)
                if self.is_training && rng.gen_bool(0.15) {
                    label = self.num_classes;
                }
                Tensor::<B, 1, Int>::from_data(
                    TensorData::from([label as i32]),
                    device,
                )
            })
            .collect::<Vec<_>>();
        let targets = Tensor::cat(targets, 0); // [B]

        // 3. Generate random Gaussian noise epsilon ~ N(0, I)
        let noise = Tensor::<B, 4>::random(
            [batch_size, 1, 28, 28],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            device,
        );

        // 4. Sample timesteps and construct corrupted_images + target
        let (timesteps, corrupted_images, target) = if self.prediction_type == "velocity" {
            // --- EDUCATIONAL: FLOW MATCHING TIMESTEP SAMPLING ---
            // Pure Logit-Normal t = sigmoid(z), z ~ N(0, 1) (Esser et al., 2024) concentrates
            // updates on mid-trajectory stroke formation, but starves t -> 0 where final stroke
            // sharpening and background cleanup occur. Default "mixed" mode uses 75% Logit-Normal
            // + 25% Uniform(0, 1) to keep mid-trajectory focus while preserving crisp endpoints.
            let mut t_floats = Vec::with_capacity(batch_size);
            for i in 0..batch_size {
                let t_1000 = if self.is_training {
                    let use_uniform = match self.timestep_sampling.as_str() {
                        "uniform" => true,
                        "logit-normal" => false,
                        _ => rng.gen_bool(0.25), // "mixed" default: 25% uniform, 75% logit-normal
                    };
                    if use_uniform {
                        rng.gen_range(0.1f32..999.9f32)
                    } else {
                        let u1: f32 = rng.gen_range(1e-6..1.0);
                        let u2: f32 = rng.gen_range(0.0..std::f32::consts::TAU);
                        let z = (-2.0 * u1.ln()).sqrt() * u2.cos();
                        let t_01 = 1.0 / (1.0 + (-z).exp());
                        (t_01 * 1000.0).clamp(0.1, 999.9)
                    }
                } else {
                    ((i as f32 + 0.5) / batch_size.max(1) as f32) * 1000.0
                };
                t_floats.push(t_1000);
            }
            let timesteps = Tensor::<B, 1>::from_floats(t_floats.as_slice(), device);
            let corrupted =
                self.scheduler
                    .add_noise_flow(clean_images.clone(), noise.clone(), timesteps.clone());
            let target_velocity = noise - clean_images;
            (timesteps, corrupted, target_velocity)
        } else {
            // --- EDUCATIONAL: DDPM DISCRETE TRAJECTORY ---
            let mut t_vec = Vec::with_capacity(batch_size);
            for _ in 0..batch_size {
                t_vec.push(rng.gen_range(0..1000) as i64);
            }
            let timesteps_int = Tensor::<B, 1, Int>::from_ints(t_vec.as_slice(), device);
            let timesteps = timesteps_int.clone().float();
            let corrupted = self.scheduler.add_noise(clean_images, noise.clone(), timesteps_int);
            (timesteps, corrupted, noise)
        };

        MnistBatch {
            corrupted_images,
            targets,
            timesteps,
            target,
        }
    }
}

/// Smooth bilinear image coordinate transformation for 2D scaling, sub-pixel translation,
/// and horizontal flipping around the `(13.5, 13.5)` canvas center with zero-padded borders.
/// Preserves thin 1-2px strokes without pixel snapping or dropout.
fn augment_image(
    image: &[[f32; 28]; 28],
    dx: f32,
    dy: f32,
    scale: f32,
    flip_h: bool,
) -> [[f32; 28]; 28] {
    let mut augmented = [[0.0f32; 28]; 28];
    let sample = |ix: i32, iy: i32| -> f32 {
        if (0..28).contains(&ix) && (0..28).contains(&iy) {
            image[iy as usize][ix as usize]
        } else {
            0.0
        }
    };

    for y in 0..28 {
        let src_y = ((y as f32 - 13.5) / scale + 13.5) - dy;
        let y0 = src_y.floor() as i32;
        if y0 < -1 || y0 >= 28 {
            continue;
        }
        let fy = src_y - y0 as f32;

        for x in 0..28 {
            let mut src_x = ((x as f32 - 13.5) / scale + 13.5) - dx;
            if flip_h {
                src_x = 27.0 - src_x;
            }
            let x0 = src_x.floor() as i32;
            if x0 < -1 || x0 >= 28 {
                continue;
            }
            let fx = src_x - x0 as f32;

            let v00 = sample(x0, y0);
            let v10 = sample(x0 + 1, y0);
            let v01 = sample(x0, y0 + 1);
            let v11 = sample(x0 + 1, y0 + 1);

            let top = v00 + fx * (v10 - v00);
            let bot = v01 + fx * (v11 - v01);
            augmented[y][x] = top + fy * (bot - top);
        }
    }
    augmented
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::Flex;

    #[test]
    fn test_batcher() {
        type TestBackend = Flex;
        let device = Default::default();
        let batcher = MnistBatcher::new(false, false, "noise".to_string(), 10);

        let item1 = MnistItem {
            image: [[0.0; 28]; 28],
            label: 3,
        };
        let item2 = MnistItem {
            image: [[1.0; 28]; 28],
            label: 7,
        };

        let batch: MnistBatch<TestBackend> = batcher.batch(vec![item1, item2], &device);

        assert_eq!(batch.corrupted_images.dims(), [2, 1, 28, 28]);
        assert_eq!(batch.targets.dims(), [2]);
        assert_eq!(batch.target.dims(), [2, 1, 28, 28]);
        assert_eq!(batch.timesteps.dims(), [2]);
    }

    #[test]
    fn test_bilinear_augment_preserves_thin_stroke_ink() {
        let mut line_img = [[0.0f32; 28]; 28];
        for y in 6..22 {
            line_img[y][10] = 1.0;
        }
        let orig_ink: f32 = line_img.iter().flat_map(|r| r.iter()).sum();

        // 1. Identity transform is exact
        let ident = augment_image(&line_img, 0.0, 0.0, 1.0, false);
        assert_eq!(ident, line_img);

        // 2. Half-pixel horizontal shift splits stroke smoothly across x=10 and x=11 and conserves ink
        let half_shift = augment_image(&line_img, 0.5, 0.0, 1.0, false);
        assert!((half_shift[12][10] - 0.5).abs() < 1e-5);
        assert!((half_shift[12][11] - 0.5).abs() < 1e-5);
        let shifted_ink: f32 = half_shift.iter().flat_map(|r| r.iter()).sum();
        assert!((shifted_ink - orig_ink).abs() < 1e-4);

        // 3. Downscaling a 1px stroke does not drop rows or break continuity
        let scaled = augment_image(&line_img, 0.25, -0.35, 0.92, false);
        for y in 8..20 {
            let row_max = scaled[y].iter().cloned().fold(0.0f32, f32::max);
            assert!(row_max > 0.45, "Row {y} lost thin stroke continuity: max={row_max}");
        }

        // 4. Horizontal flip mirrors x=10 to x=17
        let flipped = augment_image(&line_img, 0.0, 0.0, 1.0, true);
        assert!((flipped[12][17] - 1.0).abs() < 1e-5);
        assert!((flipped[12][10]).abs() < 1e-5);
    }

    #[test]
    fn test_logit_normal_velocity_timesteps() {
        let device = Default::default();
        let batcher = MnistBatcher::new(true, false, "velocity".to_string(), 10)
            .with_timestep_sampling("logit-normal".to_string());
        let items: Vec<MnistItem> = (0..256)
            .map(|i| MnistItem {
                image: [[0.5; 28]; 28],
                label: (i % 10) as u8,
            })
            .collect();

        let batch: MnistBatch<Flex> = batcher.batch(items, &device);
        let ts = batch.timesteps.into_data().into_vec::<f32>().unwrap();
        assert_eq!(ts.len(), 256);
        assert!(ts.iter().all(|&t| t > 0.0 && t < 1000.0));
        // Continuous sampling produces fractional timesteps (unlike integer DDPM steps)
        assert!(ts.iter().any(|&t| (t - t.round()).abs() > 1e-3));
        // Logit-Normal(0, 1) puts ~68.3% of mass inside [sigmoid(-1), sigmoid(1)] = [268.9, 731.1]
        // (vs only 46.2% for Uniform(0, 1000))
        let mid_count = ts.iter().filter(|&&t| (250.0..=750.0).contains(&t)).count();
        assert!(
            mid_count >= 145,
            "Expected Logit-Normal mid-trajectory concentration (>=145/256), got {mid_count}/256"
        );
    }

    #[test]
    fn test_mixed_and_uniform_velocity_timesteps() {
        let device = Default::default();
        let make_items = |n: usize| -> Vec<MnistItem> {
            (0..n)
                .map(|i| MnistItem {
                    image: [[0.5; 28]; 28],
                    label: (i % 10) as u8,
                })
                .collect()
        };

        // Default "mixed" mode (75% logit-normal + 25% uniform) hits both tails and keeps mid focus
        let mixed_batcher = MnistBatcher::new(true, false, "velocity".to_string(), 10);
        let mixed_batch: MnistBatch<Flex> = mixed_batcher.batch(make_items(1024), &device);
        let mixed_ts = mixed_batch.timesteps.into_data().into_vec::<f32>().unwrap();
        assert!(mixed_ts.iter().all(|&t| t > 0.0 && t < 1000.0));
        let low_tail = mixed_ts.iter().filter(|&&t| t < 50.0).count();
        let high_tail = mixed_ts.iter().filter(|&&t| t > 950.0).count();
        assert!(low_tail >= 3, "Expected mixed mode to cover t < 50 tail, got {low_tail}");
        assert!(high_tail >= 3, "Expected mixed mode to cover t > 950 tail, got {high_tail}");

        // Pure "uniform" mode spreads mass evenly across [0, 1000]
        let uniform_batcher = MnistBatcher::new(true, false, "velocity".to_string(), 10)
            .with_timestep_sampling("uniform".to_string());
        let uniform_batch: MnistBatch<Flex> = uniform_batcher.batch(make_items(1024), &device);
        let uniform_ts = uniform_batch.timesteps.into_data().into_vec::<f32>().unwrap();
        assert!(uniform_ts.iter().all(|&t| t > 0.0 && t < 1000.0));
        let u_low = uniform_ts.iter().filter(|&&t| t < 100.0).count();
        let u_high = uniform_ts.iter().filter(|&&t| t > 900.0).count();
        assert!(u_low >= 60, "Expected uniform mode t < 100 (~102/1024), got {u_low}");
        assert!(u_high >= 60, "Expected uniform mode t > 900 (~102/1024), got {u_high}");
    }
}
