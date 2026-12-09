use rpi4_cascade_rs::CascadeModel;
use std::time::Instant;

fn main() {
    // Standalone zero-dependency self-benchmark of the Rust LTO flat-tree kernel
    let n_features = 18usize;
    let n_classes = 4usize;

    // Synthetic 120 RF depth-2 stumps + 150 IF depth-2 nodes to verify kernel throughput cleanly
    let mut rf_roots = Vec::with_capacity(120);
    let mut rf_feat = Vec::with_capacity(360);
    let mut rf_thresh = Vec::with_capacity(360);
    let mut rf_left = Vec::with_capacity(360);
    let mut rf_right = Vec::with_capacity(360);
    let mut rf_probs = Vec::with_capacity(360 * n_classes);

    for t in 0..120 {
        let base = (t * 3) as i32;
        rf_roots.push(base);
        rf_feat.extend_from_slice(&[(t % n_features) as i32, -1, -1]);
        rf_thresh.extend_from_slice(&[100.0, 0.0, 0.0]);
        rf_left.extend_from_slice(&[base + 1, -1, -1]);
        rf_right.extend_from_slice(&[base + 2, -1, -1]);
        rf_probs.extend_from_slice(&[
            0.25, 0.25, 0.25, 0.25,
            0.90, 0.05, 0.03, 0.02,
            0.05, 0.85, 0.05, 0.05,
        ]);
    }

    let mut if_roots = Vec::with_capacity(150);
    let mut if_feat = Vec::with_capacity(450);
    let mut if_thresh = Vec::with_capacity(450);
    let mut if_left = Vec::with_capacity(450);
    let mut if_right = Vec::with_capacity(450);
    let mut if_depth = Vec::with_capacity(450);

    for t in 0..150 {
        let base = (t * 3) as i32;
        if_roots.push(base);
        if_feat.extend_from_slice(&[(t % n_features) as i32, -1, -1]);
        if_thresh.extend_from_slice(&[2.5, 0.0, 0.0]);
        if_left.extend_from_slice(&[base + 1, -1, -1]);
        if_right.extend_from_slice(&[base + 2, -1, -1]);
        if_depth.extend_from_slice(&[0.0, 12.0, 3.0]);
    }

    let center = vec![0.0; n_features];
    let scale = vec![1.0; n_features];
    let mdl = CascadeModel::from_slices(
        n_features,
        n_classes,
        &rf_roots,
        &rf_feat,
        &rf_thresh,
        &rf_left,
        &rf_right,
        &rf_probs,
        &if_roots,
        &if_feat,
        &if_thresh,
        &if_left,
        &if_right,
        &if_depth,
        &center,
        &scale,
        16.2,
    );

    let x = [42.0f64; 18];
    let mut probs = [0.0f64; 4];
    let t0 = Instant::now();
    let iters = 10_000usize;
    let mut acc = 0.0f64;
    for _ in 0..iters {
        let (_, score) = mdl.infer_single(&x, &mut probs);
        acc += score;
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "Rust kernel: {} iterations in {:.3} ms ({:.2} us/window, {:.0} windows/sec), checksum={:.2}",
        iters,
        elapsed_ms,
        (elapsed_ms * 1000.0) / iters as f64,
        (iters as f64) / (elapsed_ms / 1000.0),
        acc
    );
}
