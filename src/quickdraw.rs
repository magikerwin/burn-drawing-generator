use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::Path;
use burn::data::dataset::{vision::MnistItem, Dataset};

pub const QUICKDRAW_CLASSES: [&str; 25] = [
    "triangle", "circle", "square", "sun", "moon", "star", "tree", "flower",
    "cat", "dog", "fish", "butterfly", "cup", "key", "umbrella", "hat",
    "clock", "envelope", "toothbrush", "house", "car", "smiley face", "pants", "t-shirt", "apple"
];

pub const TRAIN_SAMPLES_PER_CLASS: usize = 5000;
pub const VAL_SAMPLES_PER_CLASS: usize = 1000;
pub const TOTAL_SAMPLES_PER_CLASS: usize = TRAIN_SAMPLES_PER_CLASS + VAL_SAMPLES_PER_CLASS;

/// Dataset struct for Quick, Draw! items streamed from official `full/binary/*.bin` vector files,
/// keeping strictly `recognized == 1` drawings and rasterizing them to antialiased `28x28` grids
/// matching Google's official Cairo recipe (`line_diameter=16`, `padding=16`, round caps).
pub struct QuickDrawDataset {
    items: Vec<MnistItem>,
}

impl QuickDrawDataset {
    /// Loads all 25 Quick, Draw! categories for either training or validation.
    pub fn new(train: bool, samples_per_class: usize) -> Self {
        Self::new_for_classes(train, samples_per_class, None)
    }

    /// Loads either all 25 categories (`class_indices = None`) or a specific subset of canonical
    /// `0..25` class indices (`Some(&[0, 8, 19])`), preserving canonical `item.label` IDs.
    pub fn new_for_classes(
        train: bool,
        samples_per_class: usize,
        class_indices: Option<&[usize]>,
    ) -> Self {
        let cache_dir = Path::new("./target/quickdraw_dataset");
        fs::create_dir_all(cache_dir).ok();

        let train_cap = if train {
            samples_per_class
        } else {
            TRAIN_SAMPLES_PER_CLASS
        };
        let total_needed = if train {
            samples_per_class + VAL_SAMPLES_PER_CLASS
        } else {
            TRAIN_SAMPLES_PER_CLASS + samples_per_class
        }
        .max(TOTAL_SAMPLES_PER_CLASS);

        // ~150 B/drawing worst-case across multi-stroke categories; 420 B/sample + 256 KB margin
        // comfortably covers >70% recognition rates in a single HTTP Range fetch.
        let min_expected_bytes = (total_needed * 300) + 64 * 1024;
        let mut items = Vec::new();

        for (label_idx, class_name) in QUICKDRAW_CLASSES.iter().enumerate() {
            if let Some(allowed) = class_indices {
                if !allowed.contains(&label_idx) {
                    continue;
                }
            }

            let file_path = cache_dir.join(format!("{}.bin", class_name));
            let needs_download = match fs::metadata(&file_path) {
                Ok(meta) => (meta.len() as usize) < min_expected_bytes,
                Err(_) => true,
            };

            if needs_download {
                println!(
                    "Downloading Quick, Draw! vector category (recognized=true): '{}'...",
                    class_name
                );
                download_class_binary_subset(class_name, total_needed, &file_path)
                    .unwrap_or_else(|e| panic!("Failed to download class '{}': {}", class_name, e));
            }

            let mut file = File::open(&file_path)
                .unwrap_or_else(|e| panic!("Failed to open cached .bin for '{}': {}", class_name, e));
            let mut buffer = Vec::new();
            file.read_to_end(&mut buffer)
                .unwrap_or_else(|e| panic!("Failed to read cached .bin for '{}': {}", class_name, e));

            let images = parse_quickdraw_bin(&buffer, total_needed).unwrap_or_else(|e| {
                panic!("Failed to parse binary drawings for '{}': {}", class_name, e)
            });

            if images.len() < total_needed {
                eprintln!(
                    "Warning: '{}' yielded {} recognized drawings (requested {}).",
                    class_name,
                    images.len(),
                    total_needed
                );
            }

            let (start_idx, count) = if train {
                (0, samples_per_class.min(images.len()))
            } else {
                let start = train_cap.min(images.len());
                (start, samples_per_class.min(images.len().saturating_sub(start)))
            };

            for img in images.into_iter().skip(start_idx).take(count) {
                items.push(MnistItem {
                    image: img,
                    label: label_idx as u8,
                });
            }
        }

        Self { items }
    }
}

impl Dataset<MnistItem> for QuickDrawDataset {
    fn get(&self, index: usize) -> Option<MnistItem> {
        self.items.get(index).cloned()
    }

    fn len(&self) -> usize {
        self.items.len()
    }
}

/// Downloads a byte prefix of `full/binary/<class>.bin` from Google Cloud Storage via HTTP Range.
fn download_class_binary_subset(
    class_name: &str,
    num_samples: usize,
    dest_path: &Path,
) -> Result<(), String> {
    let bytes_to_request = (num_samples * 420) + 256 * 1024;
    let encoded_class = class_name.replace(' ', "%20");
    let url = format!(
        "https://storage.googleapis.com/quickdraw_dataset/full/binary/{}.bin",
        encoded_class
    );
    let dest_path_buf = dest_path.to_path_buf();

    std::thread::spawn(move || {
        let client = reqwest::blocking::Client::new();
        let response = client
            .get(&url)
            .header("Range", format!("bytes=0-{}", bytes_to_request - 1))
            .send()
            .map_err(|e| format!("Request failed: {}", e))?;

        if !response.status().is_success()
            && response.status() != reqwest::StatusCode::PARTIAL_CONTENT
        {
            return Err(format!("Server returned error status: {}", response.status()));
        }

        let bytes = response
            .bytes()
            .map_err(|e| format!("Failed to read bytes: {}", e))?;
        let mut file =
            File::create(&dest_path_buf).map_err(|e| format!("Failed to create file: {}", e))?;
        file.write_all(&bytes)
            .map_err(|e| format!("Failed to write to file: {}", e))?;

        Ok(())
    })
    .join()
    .map_err(|_| "Download thread panicked".to_string())?
}

/// Parses Google Quick, Draw! `full/binary/*.bin` records (`binary_file_parser.py` format),
/// keeping strictly `recognized == 1` non-degenerate vector drawings and rasterizing up to
/// `max_drawings` into `[0.0..1.0]` antialiased `28x28` images.
///
/// Gracefully stops at EOF when encountering a range-truncated trailing record.
pub fn parse_quickdraw_bin(
    bytes: &[u8],
    max_drawings: usize,
) -> Result<Vec<[[f32; 28]; 28]>, String> {
    if bytes.len() < 17 {
        return Err("Binary QuickDraw buffer too short for a 17-byte record header".into());
    }

    let mut out = Vec::with_capacity(max_drawings);
    let mut pos = 0usize;

    while pos + 17 <= bytes.len() && out.len() < max_drawings {
        // 17-byte packed header: <Q key_id (8), 2s country (2), b recognized (1), I timestamp (4), H n_strokes (2)>
        let recognized = bytes[pos + 10];
        let n_strokes = u16::from_le_bytes([bytes[pos + 15], bytes[pos + 16]]) as usize;
        let mut p = pos + 17;

        let mut strokes: Vec<(&[u8], &[u8])> = Vec::with_capacity(n_strokes);
        let mut truncated = false;
        let mut min_x = u8::MAX;
        let mut max_x = 0u8;
        let mut min_y = u8::MAX;
        let mut max_y = 0u8;
        let mut total_pts = 0usize;

        for _ in 0..n_strokes {
            if p + 2 > bytes.len() {
                truncated = true;
                break;
            }
            let n_pts = u16::from_le_bytes([bytes[p], bytes[p + 1]]) as usize;
            p += 2;
            if p + 2 * n_pts > bytes.len() {
                truncated = true;
                break;
            }
            let xs = &bytes[p..p + n_pts];
            p += n_pts;
            let ys = &bytes[p..p + n_pts];
            p += n_pts;

            if recognized == 1 && n_pts > 0 {
                for &x in xs {
                    min_x = min_x.min(x);
                    max_x = max_x.max(x);
                }
                for &y in ys {
                    min_y = min_y.min(y);
                    max_y = max_y.max(y);
                }
                total_pts += n_pts;
                strokes.push((xs, ys));
            }
        }

        if truncated {
            break;
        }
        pos = p;

        if recognized != 1 || total_pts == 0 {
            continue;
        }
        // Reject degenerate single-dot clicks (< 8/255 span on both axes)
        if (max_x - min_x) < 8 && (max_y - min_y) < 8 {
            continue;
        }

        out.push(rasterize_strokes_28x28(
            &strokes, min_x, max_x, min_y, max_y,
        ));
    }

    if out.is_empty() {
        return Err("No valid recognized=1 drawings found in binary buffer".into());
    }
    Ok(out)
}

/// Rasterizes simplified `256x256` vector strokes to a `28x28` `[0.0..1.0]` grayscale grid
/// using 4x4 subpixel supersampling over round-cap line segments, matching Google's official
/// Cairo `vector_to_raster` recipe (`side=28`, `line_diameter=16`, `padding=16`, bbox centering).
pub fn rasterize_strokes_28x28(
    strokes: &[(&[u8], &[u8])],
    min_x: u8,
    max_x: u8,
    min_y: u8,
    max_y: u8,
) -> [[f32; 28]; 28] {
    const LINE_DIAMETER: f32 = 16.0;
    const PADDING: f32 = 16.0;
    const TOTAL_PAD: f32 = PADDING * 2.0 + LINE_DIAMETER; // 48.0
    const SCALE: f32 = 28.0 / (256.0 + TOTAL_PAD); // 28.0 / 304.0

    let dx = (255.0 - (min_x as f32 + max_x as f32)) * 0.5 + TOTAL_PAD * 0.5;
    let dy = (255.0 - (min_y as f32 + max_y as f32)) * 0.5 + TOTAL_PAD * 0.5;
    let radius = (LINE_DIAMETER * 0.5) * SCALE;
    let r2 = radius * radius;

    // 16-bit subpixel coverage bitmask per pixel (4x4 grid => 17 intensity levels in [0.0..1.0])
    let mut covered = [[0u16; 28]; 28];

    let mut draw_segment = |x0: f32, y0: f32, x1: f32, y1: f32| {
        let c_min = ((x0.min(x1) - radius).floor() as i32).clamp(0, 27) as usize;
        let c_max = ((x0.max(x1) + radius).ceil() as i32).clamp(0, 27) as usize;
        let r_min = ((y0.min(y1) - radius).floor() as i32).clamp(0, 27) as usize;
        let r_max = ((y0.max(y1) + radius).ceil() as i32).clamp(0, 27) as usize;

        let vx = x1 - x0;
        let vy = y1 - y0;
        let len_sq = vx * vx + vy * vy;

        for r in r_min..=r_max {
            for c in c_min..=c_max {
                let mut mask = covered[r][c];
                if mask == 0xFFFF {
                    continue;
                }
                for sy in 0..4 {
                    let py = r as f32 + (sy as f32 + 0.5) * 0.25;
                    let row_shift = sy * 4;
                    for sx in 0..4 {
                        let bit = 1u16 << (row_shift + sx);
                        if (mask & bit) != 0 {
                            continue;
                        }
                        let px = c as f32 + (sx as f32 + 0.5) * 0.25;
                        let wx = px - x0;
                        let wy = py - y0;
                        let t = if len_sq < 1e-12 {
                            0.0
                        } else {
                            ((wx * vx + wy * vy) / len_sq).clamp(0.0, 1.0)
                        };
                        let qx = x0 + t * vx - px;
                        let qy = y0 + t * vy - py;
                        if qx * qx + qy * qy <= r2 {
                            mask |= bit;
                        }
                    }
                }
                covered[r][c] = mask;
            }
        }
    };

    for &(xs, ys) in strokes {
        if xs.len() == 1 {
            let x0 = (xs[0] as f32 + dx) * SCALE;
            let y0 = (ys[0] as f32 + dy) * SCALE;
            draw_segment(x0, y0, x0, y0);
        } else {
            for i in 0..xs.len().saturating_sub(1) {
                let x0 = (xs[i] as f32 + dx) * SCALE;
                let y0 = (ys[i] as f32 + dy) * SCALE;
                let x1 = (xs[i + 1] as f32 + dx) * SCALE;
                let y1 = (ys[i + 1] as f32 + dy) * SCALE;
                draw_segment(x0, y0, x1, y1);
            }
        }
    }

    let mut grid = [[0.0f32; 28]; 28];
    for r in 0..28 {
        for c in 0..28 {
            let ones = covered[r][c].count_ones();
            if ones > 0 {
                grid[r][c] = ones as f32 * (1.0 / 16.0);
            }
        }
    }
    grid
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_mock_record(buf: &mut Vec<u8>, recognized: u8, strokes: &[(&[u8], &[u8])]) {
        buf.extend_from_slice(&42u64.to_le_bytes()); // key_id
        buf.extend_from_slice(b"US"); // country
        buf.push(recognized);
        buf.extend_from_slice(&1_700_000_000u32.to_le_bytes()); // timestamp
        buf.extend_from_slice(&(strokes.len() as u16).to_le_bytes());
        for &(xs, ys) in strokes {
            assert_eq!(xs.len(), ys.len());
            buf.extend_from_slice(&(xs.len() as u16).to_le_bytes());
            buf.extend_from_slice(xs);
            buf.extend_from_slice(ys);
        }
    }

    #[test]
    fn test_parse_and_rasterize_mock_quickdraw_bin() {
        let mut bin_data = Vec::new();

        // Record 0: Unrecognized scribble (recognized = 0) -> MUST be filtered out
        push_mock_record(&mut bin_data, 0, &[(&[0, 255], &[0, 255])]);

        // Record 1: Degenerate tiny dot even with recognized = 1 -> MUST be filtered out
        push_mock_record(&mut bin_data, 1, &[(&[10, 12], &[10, 11])]);

        // Record 2: Valid closed triangle (recognized = 1)
        let tri_x = [128u8, 240, 16, 128];
        let tri_y = [16u8, 240, 240, 16];
        push_mock_record(&mut bin_data, 1, &[(&tri_x, &tri_y)]);

        // Append a truncated trailing record (simulating HTTP Range boundary)
        bin_data.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7]);

        let images = parse_quickdraw_bin(&bin_data, 10).expect("Failed parsing mock .bin");
        assert_eq!(images.len(), 1, "Only the valid recognized=1 triangle should survive");

        let img = &images[0];
        // Center of hollow triangle (14, 14) must remain black (0.0), apex & base must have strong ink
        assert_eq!(img[14][14], 0.0);
        let apex_max = (2..6)
            .flat_map(|r| (12..16).map(move |c| img[r][c]))
            .fold(0.0f32, f32::max);
        let base_max = (22..26)
            .flat_map(|r| (8..20).map(move |c| img[r][c]))
            .fold(0.0f32, f32::max);
        assert!(apex_max >= 0.75, "Triangle apex missing ink: {apex_max}");
        assert!(base_max >= 0.75, "Triangle base missing ink: {base_max}");
    }

    #[test]
    fn test_quickdraw_constants() {
        assert_eq!(QUICKDRAW_CLASSES.len(), 25);
        assert_eq!(
            TOTAL_SAMPLES_PER_CLASS,
            TRAIN_SAMPLES_PER_CLASS + VAL_SAMPLES_PER_CLASS
        );
        assert!(
            TRAIN_SAMPLES_PER_CLASS > VAL_SAMPLES_PER_CLASS,
            "Training set should be larger than validation set"
        );
    }
}
