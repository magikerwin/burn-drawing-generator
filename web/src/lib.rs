use wasm_bindgen::prelude::*;
use burn::{
    backend::Flex,
    prelude::*,
    record::{BinBytesRecorder, FullPrecisionSettings, Recorder},
};
use model_shared::{Model, DDIMScheduler};

// Embed model version tag compiled into WASM metadata
const MODEL_VERSION: &str = include_str!("../../docs/weights-version.txt");

#[wasm_bindgen]
pub fn get_compiled_model_version() -> String {
    MODEL_VERSION.trim().to_string()
}

#[wasm_bindgen]
pub struct GeneratorWasm {
    model: Model<Flex>,
    device: burn::tensor::Device<Flex>,
    scheduler: DDIMScheduler,
    x_t: Tensor<Flex, 4>,
    class_ids: Tensor<Flex, 1, Int>,
    class_ids_both: Tensor<Flex, 1, Int>,
    fenceposts: Vec<f32>,
    current_step_idx: usize,
    sampler: String,
    prediction_type: String, // "noise" or "velocity"
    cfg_scale: f32,
}

#[wasm_bindgen]
impl GeneratorWasm {
    #[wasm_bindgen(constructor)]
    pub fn new(
        model_bytes: &[u8],
        num_classes: usize,
        class_id: usize,
        num_steps: usize,
        schedule: String,
        sampler: String,
        prediction_type: Option<String>,
        cfg_scale: Option<f32>,
    ) -> Result<GeneratorWasm, JsValue> {
        console_error_panic_hook::set_once();
        let device = Default::default();
        
        let recorder = BinBytesRecorder::<FullPrecisionSettings>::default();
        let bytes_vec = model_shared::upgrade_burn_016_generator_bin(model_bytes)
            .unwrap_or_else(|| model_bytes.to_vec());
        let record = recorder
            .load(bytes_vec, &device)
            .map_err(|e| JsValue::from_str(&format!("Failed to load model weights: {:?}", e)))?;
            
        let model = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            Model::<Flex>::new(&device, num_classes).load_record(record)
        }))
        .map_err(|err| {
            let msg = if let Some(s) = err.downcast_ref::<&str>() {
                s.to_string()
            } else if let Some(s) = err.downcast_ref::<String>() {
                s.to_string()
            } else {
                "Shape/structural mismatch between the compiled WASM model and the downloaded weights file.".to_string()
            };
            JsValue::from_str(&format!(
                "Model load failed: {}. ACTION required: Please retrain the dataset using the latest model architecture, convert and publish the weights locally using 'cargo run --release --bin publish_weights -- <version>', and commit & push the updated version files to GitHub to deploy matching assets.",
                msg
            ))
        })?;
        let scheduler = DDIMScheduler::new(1000, 1e-4, 0.02);
        
        let x_t = Tensor::<Flex, 4>::random(
            [1, 1, 28, 28],
            burn::tensor::Distribution::Normal(0.0, 1.0),
            &device,
        );
        let class_ids = Tensor::<Flex, 1, Int>::from_ints([class_id as i32], &device);
        let class_ids_both =
            Tensor::<Flex, 1, Int>::from_ints([class_id as i32, model.unet.num_classes as i32], &device);
        let fenceposts = DDIMScheduler::build_schedule_fenceposts(num_steps, &schedule);
        
        let prediction_type_str = prediction_type.unwrap_or_else(|| "noise".to_string());
        let prediction_type = if prediction_type_str == "velocity" {
            "velocity".to_string()
        } else {
            "noise".to_string()
        };
        
        let cfg_scale_val = cfg_scale.unwrap_or(1.0);
        
        Ok(Self {
            model,
            device,
            scheduler,
            x_t,
            class_ids,
            class_ids_both,
            fenceposts,
            current_step_idx: 0,
            sampler,
            prediction_type,
            cfg_scale: cfg_scale_val,
        })
    }
    
    pub fn total_steps(&self) -> usize {
        self.fenceposts.len().saturating_sub(1)
    }
    
    pub fn current_step(&self) -> usize {
        self.current_step_idx
    }
    
    pub fn is_complete(&self) -> bool {
        self.current_step_idx >= self.total_steps()
    }
    
    pub fn get_current_pixels(&self) -> Result<Vec<f32>, JsValue> {
        let data = self.x_t.clone().into_data().into_vec::<f32>()
            .map_err(|e| JsValue::from_str(&format!("Failed to extract tensor data: {:?}", e)))?;
        let pixels = data.into_iter()
            .map(|val| {
                let denorm = (val + 1.0) * 127.5;
                denorm.clamp(0.0, 255.0)
            })
            .collect();
        Ok(pixels)
    }
    
    pub fn step(&mut self) -> Result<Option<Vec<f32>>, JsValue> {
        if self.is_complete() {
            return Ok(None);
        }
        
        let n_steps = self.total_steps();
        let i = self.current_step_idx;
        let s_curr = self.fenceposts[i];
        let s_next = self.fenceposts[i + 1];

        let cfg_at_step = |step_idx: usize| -> f32 {
            let progress = if n_steps > 1 {
                step_idx as f32 / (n_steps - 1) as f32
            } else {
                0.0
            };
            1.0 + (self.cfg_scale - 1.0) * (1.0 - progress)
        };
        let step_cfg = cfg_at_step(i);
        let next_step_cfg = cfg_at_step((i + 1).min(n_steps - 1));
        
        // Define batched guided forward pass closure (B=2 when CFG != 1.0)
        let unet_forward = |x: Tensor<Flex, 4>, t_val: f32, current_cfg: f32| -> Tensor<Flex, 4> {
            if (current_cfg - 1.0).abs() < 1e-6 {
                let t_tensor = Tensor::<Flex, 1>::from_floats([t_val], &self.device);
                self.model.unet.forward(x, t_tensor, self.class_ids.clone())
            } else {
                let x_both = Tensor::cat(vec![x.clone(), x], 0);
                let t_both = Tensor::<Flex, 1>::from_floats([t_val, t_val], &self.device);
                let out_both = self.model.unet.forward(x_both, t_both, self.class_ids_both.clone());
                let out_cond = out_both.clone().slice([0..1, 0..1, 0..28, 0..28]);
                let out_uncond = out_both.slice([1..2, 0..1, 0..28, 0..28]);
                out_uncond.clone() + (out_cond - out_uncond).mul_scalar(current_cfg)
            }
        };
        
        if self.prediction_type == "velocity" {
            let dt = s_curr - s_next;
            let t_unet = (s_curr * 1000.0).min(999.0);
            let out_1 = unet_forward(self.x_t.clone(), t_unet, step_cfg);
            
            if self.sampler == "heun" && i + 1 < n_steps {
                let x_prev_pred = self.x_t.clone() - out_1.clone().mul_scalar(dt);
                let prev_t_unet = (s_next * 1000.0).min(999.0);
                let out_2 = unet_forward(x_prev_pred, prev_t_unet, next_step_cfg);
                let v_avg = (out_1 + out_2).mul_scalar(0.5);
                self.x_t = self.x_t.clone() - v_avg.mul_scalar(dt);
            } else {
                self.x_t = self.x_t.clone() - out_1.mul_scalar(dt);
            }
        } else {
            let t = (s_curr * 999.0).round() as usize;
            let prev_t = if i + 1 < n_steps {
                Some((s_next * 999.0).round() as usize)
            } else {
                None
            };
            let epsilon_1 = unet_forward(self.x_t.clone(), t as f32, step_cfg);
            
            if self.sampler == "heun" && prev_t.is_some() {
                let prev_t_val = prev_t.unwrap();
                let alpha_t = self.scheduler.alphas_cumprod[t];
                let alpha_prev = self.scheduler.alphas_cumprod[prev_t_val];
                let beta_t = 1.0 - alpha_t;
                let beta_prev = 1.0 - alpha_prev;
                
                let x0_1 = (self.x_t.clone() - epsilon_1.clone().mul_scalar(beta_t.sqrt()))
                    .div_scalar(alpha_t.sqrt());
                let x_prev_pred = x0_1.clone().mul_scalar(alpha_prev.sqrt())
                    + epsilon_1.clone().mul_scalar(beta_prev.sqrt());
                let epsilon_2 = unet_forward(x_prev_pred.clone(), prev_t_val as f32, next_step_cfg);
                let x0_2 = (x_prev_pred - epsilon_2.clone().mul_scalar(beta_prev.sqrt()))
                    .div_scalar(alpha_prev.sqrt());
                let x0_avg = (x0_1 + x0_2).mul_scalar(0.5);
                let epsilon_avg = (epsilon_1 + epsilon_2).mul_scalar(0.5);
                self.x_t = x0_avg.mul_scalar(alpha_prev.sqrt()) + epsilon_avg.mul_scalar(beta_prev.sqrt());
            } else {
                self.x_t = self.scheduler.step(self.x_t.clone(), epsilon_1, t, prev_t);
            }
        }
        
        self.current_step_idx += 1;
        
        let pixels = self.get_current_pixels()?;
        Ok(Some(pixels))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use wasm_bindgen_test::*;
    use burn::record::Recorder;

    #[test]
    fn test_generator_wasm_host_cfg_modes() {
        let device = Default::default();
        let model = Model::<Flex>::new(&device, 10);
        let recorder = BinBytesRecorder::<FullPrecisionSettings>::default();
        let bytes = recorder.record(model.into_record(), ()).unwrap();

        for (sampler, pred_type) in [("ddim", "noise"), ("heun", "velocity")] {
            let mut gen = GeneratorWasm::new(
                &bytes,
                10,
                3,
                3,
                "quadratic".to_string(),
                sampler.to_string(),
                Some(pred_type.to_string()),
                Some(4.0),
            )
            .unwrap();
            let mut count = 0;
            while let Some(pixels) = gen.step().unwrap() {
                assert_eq!(pixels.len(), 784);
                assert!(pixels.iter().all(|p| p.is_finite()));
                count += 1;
            }
            assert_eq!(count, 3);
            assert!(gen.is_complete());
        }
    }

    #[wasm_bindgen_test]
    fn test_generator_wasm_creation() {
        let device = Default::default();
        let model = Model::<Flex>::new(&device, 10);
        
        // Serialize the model's record in memory to get bytes
        let recorder = BinBytesRecorder::<FullPrecisionSettings>::default();
        let bytes = recorder.record(model.into_record(), ()).unwrap();
        
        // Create GeneratorWasm from those bytes (DDPM mode)
        let mut generator = GeneratorWasm::new(&bytes, 10, 3, 5, "linear".to_string(), "ddim".to_string(), Some("noise".to_string()), Some(3.0)).unwrap();
        assert_eq!(generator.total_steps(), 5);
        assert_eq!(generator.current_step(), 0);
        assert!(!generator.is_complete());
        
        // Get initial pixels
        let initial_pixels = generator.get_current_pixels().unwrap();
        assert_eq!(initial_pixels.len(), 784);
        
        // Step once
        let step_pixels = generator.step().unwrap().unwrap();
        assert_eq!(step_pixels.len(), 784);
        assert_eq!(generator.current_step(), 1);

        // Create GeneratorWasm from those bytes (Flow Matching mode)
        let mut generator_fm = GeneratorWasm::new(&bytes, 10, 3, 5, "linear".to_string(), "ddim".to_string(), Some("velocity".to_string()), Some(3.0)).unwrap();
        assert_eq!(generator_fm.total_steps(), 5);
        assert_eq!(generator_fm.current_step(), 0);
        
        let step_pixels_fm = generator_fm.step().unwrap().unwrap();
        assert_eq!(step_pixels_fm.len(), 784);
        assert_eq!(generator_fm.current_step(), 1);
    }
}
