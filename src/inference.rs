use crate::model::Model;
use burn::{
    backend::NdArray,
    prelude::*,
    record::{CompactRecorder, Recorder},
};

/// Loads the trained model weights from the artifact directory and returns the Model.
pub fn load_model(artifact_dir: &str, device: &<NdArray as Backend>::Device, num_classes: usize) -> Model<NdArray> {
    let recorder = CompactRecorder::new();
    
    // Load the saved weights using the compact recorder
    let record = recorder
        .load(format!("{artifact_dir}/model").into(), device)
        .expect("Failed to load model parameters");

    // Reconstruct the model architecture and load the weights
    Model::<NdArray>::new(device, num_classes).load_record(record)
}

/// Helper function to convert a 4D image tensor in [-1, 1] range to a 1D pixel array in [0, 255] range.
fn tensor_to_pixels<B: Backend>(tensor: Tensor<B, 4>) -> Vec<f32> {
    let data = tensor.into_data().into_vec::<f32>().expect("Failed to extract tensor data");
    data.into_iter()
        .map(|val| {
            let denorm = (val + 1.0) * 127.5;
            denorm.clamp(0.0, 255.0)
        })
        .collect()
}

/// Generates a drawing using the iterative DDIM or Flow Matching reverse process.
/// Returns a history of intermediate images (each flattened to 784 pixels in [0, 255] range).
pub fn generate_image_steps(
    model: &Model<NdArray>,
    device: &<NdArray as Backend>::Device,
    class_id: usize,
    num_steps: usize,
    schedule: &str,
    sampler: &str,
    prediction_type: &str,
    cfg_scale: f32,
) -> Vec<Vec<f32>> {
    let scheduler = model_shared::DDIMScheduler::new(1000, 1e-4, 0.02);
    
    // Start with random Gaussian noise x_T ~ N(0, I)
    let mut x_t = Tensor::<NdArray, 4>::random(
        [1, 1, 28, 28],
        burn::tensor::Distribution::Normal(0.0, 1.0),
        device,
    );
    
    let class_ids = Tensor::<NdArray, 1, Int>::from_ints([class_id as i32], device);
    
    // --- EDUCATIONAL: CLASSIFIER-FREE GUIDANCE (CFG) FORWARD PASS ---
    // Classifier-Free Guidance (CFG) shifts the model's prediction away from an unconditional baseline.
    // We define a helper closure that evaluates the network twice (if cfg_scale != 1.0):
    //   - Once conditionally: model.unet.forward(x, t, class_id)
    //   - Once unconditionally: model.unet.forward(x, t, num_classes) where num_classes is the reserved "null" class
    // We then extrapolate:
    //   guided_out = uncond_out + cfg_scale * (cond_out - uncond_out)
    // When cfg_scale is 1.0, we bypass this and run standard conditional inference.
    let unet_forward = |x: Tensor<NdArray, 4>, t_tensor: Tensor<NdArray, 1>, current_cfg: f32| -> Tensor<NdArray, 4> {
        if current_cfg == 1.0 {
            model.unet.forward(x, t_tensor, class_ids.clone())
        } else {
            let class_ids_uncond = Tensor::<NdArray, 1, Int>::from_ints([model.unet.num_classes as i32], device);
            let out_cond = model.unet.forward(x.clone(), t_tensor.clone(), class_ids.clone());
            let out_uncond = model.unet.forward(x, t_tensor, class_ids_uncond);
            out_uncond.clone() + (out_cond - out_uncond).mul_scalar(current_cfg)
        }
    };
    
    // Generate N + 1 normalized fenceposts from 1.0 (pure noise) down to 0.0 (clean image)
    let fenceposts = model_shared::DDIMScheduler::build_schedule_fenceposts(num_steps, schedule);
    let n_steps = fenceposts.len() - 1;
    
    let mut history = Vec::with_capacity(n_steps + 1);
    
    // Push the initial noise state
    history.push(tensor_to_pixels(x_t.clone()));
    
    let cfg_at_step = |step_idx: usize| -> f32 {
        let progress = if n_steps > 1 {
            step_idx as f32 / (n_steps - 1) as f32
        } else {
            0.0
        };
        1.0 + (cfg_scale - 1.0) * (1.0 - progress)
    };

    // Sampler Denoising Loop across N non-zero intervals
    for i in 0..n_steps {
        let s_curr = fenceposts[i];
        let s_next = fenceposts[i + 1];
        let step_cfg = cfg_at_step(i);
        let next_step_cfg = cfg_at_step((i + 1).min(n_steps - 1));
        
        if prediction_type == "velocity" {
            // Flow Matching integrates exact continuous intervals from t=1.0 to t=0.0
            let dt = s_curr - s_next;
            let t_unet = (s_curr * 1000.0).min(999.0);
            let timesteps = Tensor::<NdArray, 1>::from_floats([t_unet], device);
            let out_1 = unet_forward(x_t.clone(), timesteps, step_cfg);
            
            if sampler == "heun" && i + 1 < n_steps {
                let x_prev_pred = x_t.clone() - out_1.clone().mul_scalar(dt);
                let prev_t_unet = (s_next * 1000.0).min(999.0);
                let prev_timesteps = Tensor::<NdArray, 1>::from_floats([prev_t_unet], device);
                let out_2 = unet_forward(x_prev_pred, prev_timesteps, next_step_cfg);
                let v_avg = (out_1 + out_2).mul_scalar(0.5);
                x_t = x_t.clone() - v_avg.mul_scalar(dt);
            } else {
                x_t = x_t.clone() - out_1.mul_scalar(dt);
            }
        } else {
            // DDPM / DDIM discrete index mapping
            let t = (s_curr * 999.0).round() as usize;
            let prev_t = if i + 1 < n_steps {
                Some((s_next * 999.0).round() as usize)
            } else {
                None
            };
            let timesteps = Tensor::<NdArray, 1>::from_floats([t as f32], device);
            let epsilon_1 = unet_forward(x_t.clone(), timesteps, step_cfg);
            
            if sampler == "heun" && prev_t.is_some() {
                let prev_t_val = prev_t.unwrap();
                let alpha_t = scheduler.alphas_cumprod[t];
                let alpha_prev = scheduler.alphas_cumprod[prev_t_val];
                let beta_t = 1.0 - alpha_t;
                let beta_prev = 1.0 - alpha_prev;
                
                let x0_1 = (x_t.clone() - epsilon_1.clone().mul_scalar(beta_t.sqrt()))
                    .div_scalar(alpha_t.sqrt());
                let x_prev_pred = x0_1.clone().mul_scalar(alpha_prev.sqrt())
                    + epsilon_1.clone().mul_scalar(beta_prev.sqrt());
                let prev_timesteps = Tensor::<NdArray, 1>::from_floats([prev_t_val as f32], device);
                let epsilon_2 = unet_forward(x_prev_pred.clone(), prev_timesteps, next_step_cfg);
                let x0_2 = (x_prev_pred - epsilon_2.clone().mul_scalar(beta_prev.sqrt()))
                    .div_scalar(alpha_prev.sqrt());
                let x0_avg = (x0_1 + x0_2).mul_scalar(0.5);
                let epsilon_avg = (epsilon_1 + epsilon_2).mul_scalar(0.5);
                x_t = x0_avg.mul_scalar(alpha_prev.sqrt()) + epsilon_avg.mul_scalar(beta_prev.sqrt());
            } else {
                x_t = scheduler.step(x_t, epsilon_1, t, prev_t);
            }
        }
        
        // Push intermediate drawing state
        history.push(tensor_to_pixels(x_t.clone()));
    }
    
    history
}

/// Batched final-frame generation from pre-sampled initial noise `x_init` [B, 1, 28, 28].
/// Uses the exact same schedule, CFG schedule, and solver math as `generate_image_steps`,
/// while batching all B samples (and conditional + unconditional CFG passes) together.
pub fn generate_batch_from_noise<B: Backend>(
    model: &Model<B>,
    device: &B::Device,
    mut x_t: Tensor<B, 4>,
    class_ids_slice: &[usize],
    num_steps: usize,
    schedule: &str,
    sampler: &str,
    prediction_type: &str,
    cfg_scale: f32,
) -> Vec<Vec<f32>> {
    let batch_size = class_ids_slice.len();
    assert_eq!(x_t.shape().dims, [batch_size, 1, 28, 28]);

    let scheduler = model_shared::DDIMScheduler::new(1000, 1e-4, 0.02);
    let cond_ints: Vec<i32> = class_ids_slice.iter().map(|&c| c as i32).collect();
    let class_ids = Tensor::<B, 1, Int>::from_ints(cond_ints.as_slice(), device);
    let uncond_ints = vec![model.unet.num_classes as i32; batch_size];
    let class_ids_uncond = Tensor::<B, 1, Int>::from_ints(uncond_ints.as_slice(), device);
    let class_ids_both = Tensor::cat(vec![class_ids.clone(), class_ids_uncond], 0);

    let unet_forward = |x: Tensor<B, 4>, t_val: f32, current_cfg: f32| -> Tensor<B, 4> {
        if (current_cfg - 1.0).abs() < 1e-6 {
            let t_tensor = Tensor::<B, 1>::from_floats(vec![t_val; batch_size].as_slice(), device);
            model.unet.forward(x, t_tensor, class_ids.clone())
        } else {
            let x_both = Tensor::cat(vec![x.clone(), x], 0);
            let t_both = Tensor::<B, 1>::from_floats(vec![t_val; batch_size * 2].as_slice(), device);
            let out_both = model.unet.forward(x_both, t_both, class_ids_both.clone());
            let out_cond = out_both.clone().slice([0..batch_size, 0..1, 0..28, 0..28]);
            let out_uncond = out_both.slice([batch_size..(batch_size * 2), 0..1, 0..28, 0..28]);
            out_uncond.clone() + (out_cond - out_uncond).mul_scalar(current_cfg)
        }
    };

    let fenceposts = model_shared::DDIMScheduler::build_schedule_fenceposts(num_steps, schedule);
    let n_steps = fenceposts.len() - 1;

    let cfg_at_step = |step_idx: usize| -> f32 {
        let progress = if n_steps > 1 {
            step_idx as f32 / (n_steps - 1) as f32
        } else {
            0.0
        };
        1.0 + (cfg_scale - 1.0) * (1.0 - progress)
    };

    for i in 0..n_steps {
        let s_curr = fenceposts[i];
        let s_next = fenceposts[i + 1];
        let step_cfg = cfg_at_step(i);
        let next_step_cfg = cfg_at_step((i + 1).min(n_steps - 1));

        if prediction_type == "velocity" {
            let dt = s_curr - s_next;
            let t_unet = (s_curr * 1000.0).min(999.0);
            let out_1 = unet_forward(x_t.clone(), t_unet, step_cfg);

            if sampler == "heun" && i + 1 < n_steps {
                let x_prev_pred = x_t.clone() - out_1.clone().mul_scalar(dt);
                let prev_t_unet = (s_next * 1000.0).min(999.0);
                let out_2 = unet_forward(x_prev_pred, prev_t_unet, next_step_cfg);
                let v_avg = (out_1 + out_2).mul_scalar(0.5);
                x_t = x_t.clone() - v_avg.mul_scalar(dt);
            } else {
                x_t = x_t.clone() - out_1.mul_scalar(dt);
            }
        } else {
            let t = (s_curr * 999.0).round() as usize;
            let prev_t = if i + 1 < n_steps {
                Some((s_next * 999.0).round() as usize)
            } else {
                None
            };
            let epsilon_1 = unet_forward(x_t.clone(), t as f32, step_cfg);
            if sampler == "heun" && prev_t.is_some() {
                let prev_t_val = prev_t.unwrap();
                let alpha_t = scheduler.alphas_cumprod[t];
                let alpha_prev = scheduler.alphas_cumprod[prev_t_val];
                let beta_t = 1.0 - alpha_t;
                let beta_prev = 1.0 - alpha_prev;

                let x0_1 = (x_t.clone() - epsilon_1.clone().mul_scalar(beta_t.sqrt()))
                    .div_scalar(alpha_t.sqrt());
                let x_prev_pred = x0_1.clone().mul_scalar(alpha_prev.sqrt())
                    + epsilon_1.clone().mul_scalar(beta_prev.sqrt());
                let epsilon_2 = unet_forward(x_prev_pred.clone(), prev_t_val as f32, next_step_cfg);
                let x0_2 = (x_prev_pred - epsilon_2.clone().mul_scalar(beta_prev.sqrt()))
                    .div_scalar(alpha_prev.sqrt());
                let x0_avg = (x0_1 + x0_2).mul_scalar(0.5);
                let epsilon_avg = (epsilon_1 + epsilon_2).mul_scalar(0.5);
                x_t = x0_avg.mul_scalar(alpha_prev.sqrt()) + epsilon_avg.mul_scalar(beta_prev.sqrt());
            } else {
                x_t = scheduler.step(x_t, epsilon_1, t, prev_t);
            }
        }
    }

    let flat = tensor_to_pixels(x_t);
    flat.chunks_exact(784).map(|c| c.to_vec()).collect()
}

/// Renders a 784-pixel drawing to the console as ASCII art.
pub fn render_ascii(pixels: &[f32]) {
    assert_eq!(pixels.len(), 784);
    for y in 0..28 {
        let mut line = String::new();
        for x in 0..28 {
            let val = pixels[y * 28 + x];
            let char = if val > 200.0 {
                "#"
            } else if val > 150.0 {
                "%"
            } else if val > 100.0 {
                "*"
            } else if val > 50.0 {
                "."
            } else {
                " "
            };
            line.push_str(char);
        }
        println!("{}", line);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::backend::NdArray;

    #[test]
    fn test_generate_image_steps() {
        let device = Default::default();
        let model = Model::<NdArray>::new(&device, 10);
        
        // Generate with 5 steps for test performance (DDPM mode)
        let history = generate_image_steps(&model, &device, 3, 5, "linear", "ddim", "noise", 1.0);
        assert_eq!(history.len(), 6); // 1 initial noise state + 5 denoising steps
        assert_eq!(history[0].len(), 784);

        // Generate with 5 steps for test performance (Flow Matching mode)
        let history_fm = generate_image_steps(&model, &device, 3, 5, "linear", "ddim", "velocity", 1.0);
        assert_eq!(history_fm.len(), 6);
        assert_eq!(history_fm[0].len(), 784);
    }
}
