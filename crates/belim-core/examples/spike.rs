//! M1 inference spike: load both BlazePose ONNX models with tract, run them on the test frame
//! with a naive centre crop, and print shapes and timings.
use std::time::Instant;
use tract_onnx::prelude::*;

fn load(path: &str, side: usize) -> TractResult<Arc<TypedRunnableModel>> {
    let t = Instant::now();
    let m = tract_onnx::onnx()
        .model_for_path(path)?
        .with_input_fact(0, f32::fact([1, side, side, 3]).into())?
        .into_optimized()?
        .into_runnable()?;
    println!(
        "{path}: load+optimise {:.0} ms",
        t.elapsed().as_secs_f64() * 1e3
    );
    Ok(m)
}

/// Naive centre square crop resized (nearest) to `side`, scaled by `a * v + b`.
fn centre_crop(img: &image::RgbImage, side: usize, a: f32, b: f32) -> Tensor {
    let (w, h) = img.dimensions();
    let s = w.min(h) as f32;
    let (x0, y0) = ((w as f32 - s) / 2.0, (h as f32 - s) / 2.0);
    let mut data = Vec::with_capacity(side * side * 3);
    for v in 0..side {
        for u in 0..side {
            let x = (x0 + (u as f32 + 0.5) * s / side as f32) as u32;
            let y = (y0 + (v as f32 + 0.5) * s / side as f32) as u32;
            let p = img.get_pixel(x.min(w - 1), y.min(h - 1));
            data.extend(p.0.iter().map(|&c| a * c as f32 + b));
        }
    }
    Tensor::from_shape(&[1, side, side, 3], &data).unwrap()
}

fn bench(name: &str, m: &Arc<TypedRunnableModel>, input: &Tensor) -> TractResult<TVec<TValue>> {
    let mut out = m.run(tvec!(input.clone().into()))?;
    let n = 20;
    let t = Instant::now();
    for _ in 0..n {
        out = m.run(tvec!(input.clone().into()))?;
    }
    println!(
        "{name}: {:.2} ms/run (mean of {n})",
        t.elapsed().as_secs_f64() * 1e3 / n as f64
    );
    for (i, o) in out.iter().enumerate() {
        println!("  output {i}: shape {:?}", o.shape());
    }
    Ok(out)
}

fn main() -> TractResult<()> {
    let img = image::open("reference/test_frame_480.png")?.to_rgb8();
    let det = load("models/pose_detection.onnx", 224)?;
    let lmk = load("models/pose_landmark_full.onnx", 256)?;

    let out = bench("detector", &det, &centre_crop(&img, 224, 1.0 / 127.5, -1.0))?;
    let logits = out[1].to_plain_array_view::<f32>()?;
    let best = logits.iter().cloned().fold(f32::MIN, f32::max);
    println!("  best score {:.3}", 1.0 / (1.0 + (-best).exp()));

    let out = bench("landmarks", &lmk, &centre_crop(&img, 256, 1.0 / 255.0, 0.0))?;
    println!(
        "  pose-present {:.3}",
        out[1].to_plain_array_view::<f32>()?[[0, 0]]
    );
    let l = out[0].to_plain_array_view::<f32>()?;
    println!("  nose (crop px) {:.1}, {:.1}", l[[0, 0]], l[[0, 1]]);
    Ok(())
}
