use std::ffi::c_void;
use std::os::raw::{c_char, c_int};
use std::slice;
use std::time::Instant;

#[repr(C)]
#[derive(Clone, Copy)]
struct RfNode {
    threshold: f64,
    feature: i32,
    left: i32,
    right: i32,
    prob_offset: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct IfNode {
    threshold: f64,
    depth: f64,
    feature: i32,
    left: i32,
    right: i32,
}

pub struct CascadeModel {
    pub n_features: usize,
    pub n_classes: usize,
    pub n_rf_trees: usize,
    pub n_if_trees: usize,
    pub c_max: f64,
    rf_roots: Vec<i32>,
    rf_nodes: Vec<RfNode>,
    rf_probs: Vec<f64>,
    if_roots: Vec<i32>,
    if_nodes: Vec<IfNode>,
    scaler_center: Vec<f64>,
    scaler_scale: Vec<f64>,
}

impl CascadeModel {
    #[allow(clippy::too_many_arguments)]
    pub fn from_slices(
        n_features: usize,
        n_classes: usize,
        rf_roots: &[i32],
        rf_feat: &[i32],
        rf_thresh: &[f64],
        rf_left: &[i32],
        rf_right: &[i32],
        rf_probs_flat: &[f64],
        if_roots: &[i32],
        if_feat: &[i32],
        if_thresh: &[f64],
        if_left: &[i32],
        if_right: &[i32],
        if_depth: &[f64],
        scaler_center: &[f64],
        scaler_scale: &[f64],
        c_max: f64,
    ) -> Self {
        let rf_nodes = (0..rf_feat.len())
            .map(|i| RfNode {
                threshold: rf_thresh[i],
                feature: rf_feat[i],
                left: rf_left[i],
                right: rf_right[i],
                prob_offset: i * n_classes,
            })
            .collect();

        let if_nodes = (0..if_feat.len())
            .map(|i| IfNode {
                threshold: if_thresh[i],
                depth: if_depth[i],
                feature: if_feat[i],
                left: if_left[i],
                right: if_right[i],
            })
            .collect();

        Self {
            n_features,
            n_classes,
            n_rf_trees: rf_roots.len(),
            n_if_trees: if_roots.len(),
            c_max,
            rf_roots: rf_roots.to_vec(),
            rf_nodes,
            rf_probs: rf_probs_flat.to_vec(),
            if_roots: if_roots.to_vec(),
            if_nodes,
            scaler_center: scaler_center.to_vec(),
            scaler_scale: scaler_scale.to_vec(),
        }
    }

    #[inline(always)]
    pub fn infer_single(&self, x: &[f64], out_probs: &mut [f64]) -> (usize, f64) {
        for p in out_probs.iter_mut() {
            *p = 0.0;
        }

        for &root in &self.rf_roots {
            let mut nid = root;
            loop {
                let node = &self.rf_nodes[nid as usize];
                if node.left == -1 {
                    let leaf = &self.rf_probs[node.prob_offset..node.prob_offset + self.n_classes];
                    for (dst, &src) in out_probs.iter_mut().zip(leaf.iter()) {
                        *dst += src;
                    }
                    break;
                }
                nid = if x[node.feature as usize] <= node.threshold {
                    node.left
                } else {
                    node.right
                };
            }
        }

        let inv_rf = 1.0 / (self.n_rf_trees as f64);
        let mut best_idx = 0usize;
        let mut best_prob = -1.0f64;
        for (k, p) in out_probs.iter_mut().enumerate() {
            *p *= inv_rf;
            if *p > best_prob {
                best_prob = *p;
                best_idx = k;
            }
        }

        let mut z_buf = [0.0f64; 64];
        let mut z_heap = Vec::new();
        let z: &mut [f64] = if self.n_features <= 64 {
            &mut z_buf[..self.n_features]
        } else {
            z_heap.resize(self.n_features, 0.0);
            &mut z_heap
        };

        for i in 0..self.n_features {
            let v = if x[i] > 0.0 { x[i] } else { 0.0 };
            z[i] = (v.ln_1p() - self.scaler_center[i]) / self.scaler_scale[i];
        }

        let mut total_depth = 0.0f64;
        for &root in &self.if_roots {
            let mut nid = root;
            loop {
                let node = &self.if_nodes[nid as usize];
                if node.left == -1 {
                    total_depth += node.depth;
                    break;
                }
                nid = if z[node.feature as usize] <= node.threshold {
                    node.left
                } else {
                    node.right
                };
            }
        }

        let mean_depth = total_depth / (self.n_if_trees as f64);
        let if_score = (-mean_depth / self.c_max).exp2();
        (best_idx, if_score)
    }
}

static ENGINE_NAME: &[u8] = b"Rust (--release LTO) Native Flat-Tree Engine\0";

#[no_mangle]
pub extern "C" fn cascade_engine_name() -> *const c_char {
    ENGINE_NAME.as_ptr() as *const c_char
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn cascade_create(
    n_features: c_int,
    n_classes: c_int,
    n_rf_trees: c_int,
    rf_roots: *const i32,
    n_rf_nodes: c_int,
    rf_feat: *const i32,
    rf_thresh: *const f64,
    rf_left: *const i32,
    rf_right: *const i32,
    rf_probs_flat: *const f64,
    n_if_trees: c_int,
    if_roots: *const i32,
    n_if_nodes: c_int,
    if_feat: *const i32,
    if_thresh: *const f64,
    if_left: *const i32,
    if_right: *const i32,
    if_depth: *const f64,
    scaler_center: *const f64,
    scaler_scale: *const f64,
    c_max: f64,
) -> *mut c_void {
    let nf = n_features as usize;
    let nc = n_classes as usize;
    let nrft = n_rf_trees as usize;
    let nrfn = n_rf_nodes as usize;
    let nift = n_if_trees as usize;
    let nifn = n_if_nodes as usize;

    let mdl = CascadeModel::from_slices(
        nf,
        nc,
        slice::from_raw_parts(rf_roots, nrft),
        slice::from_raw_parts(rf_feat, nrfn),
        slice::from_raw_parts(rf_thresh, nrfn),
        slice::from_raw_parts(rf_left, nrfn),
        slice::from_raw_parts(rf_right, nrfn),
        slice::from_raw_parts(rf_probs_flat, nrfn * nc),
        slice::from_raw_parts(if_roots, nift),
        slice::from_raw_parts(if_feat, nifn),
        slice::from_raw_parts(if_thresh, nifn),
        slice::from_raw_parts(if_left, nifn),
        slice::from_raw_parts(if_right, nifn),
        slice::from_raw_parts(if_depth, nifn),
        slice::from_raw_parts(scaler_center, nf),
        slice::from_raw_parts(scaler_scale, nf),
        c_max,
    );
    Box::into_raw(Box::new(mdl)) as *mut c_void
}

#[no_mangle]
pub unsafe extern "C" fn cascade_free(handle: *mut c_void) {
    if !handle.is_null() {
        drop(Box::from_raw(handle as *mut CascadeModel));
    }
}

#[no_mangle]
pub unsafe extern "C" fn cascade_infer(
    handle: *const c_void,
    x_vec: *const f64,
    out_probs: *mut f64,
    out_rf_pred_idx: *mut c_int,
    out_if_score: *mut f64,
    out_latency_ms: *mut f64,
) -> c_int {
    if handle.is_null()
        || x_vec.is_null()
        || out_probs.is_null()
        || out_rf_pred_idx.is_null()
        || out_if_score.is_null()
        || out_latency_ms.is_null()
    {
        return -1;
    }
    let mdl = &*(handle as *const CascadeModel);
    let x = slice::from_raw_parts(x_vec, mdl.n_features);
    let probs = slice::from_raw_parts_mut(out_probs, mdl.n_classes);
    let t0 = Instant::now();
    let (best_idx, if_score) = mdl.infer_single(x, probs);
    *out_latency_ms = t0.elapsed().as_secs_f64() * 1000.0;
    *out_rf_pred_idx = best_idx as c_int;
    *out_if_score = if_score;
    0
}

#[no_mangle]
pub unsafe extern "C" fn cascade_benchmark(
    handle: *const c_void,
    n_samples: c_int,
    x_matrix: *const f64,
    iterations: c_int,
    out_latencies_ms: *mut f64,
    out_total_elapsed_ms: *mut f64,
) -> c_int {
    if handle.is_null()
        || x_matrix.is_null()
        || n_samples <= 0
        || iterations <= 0
        || out_latencies_ms.is_null()
        || out_total_elapsed_ms.is_null()
    {
        return -1;
    }
    let mdl = &*(handle as *const CascadeModel);
    let ns = n_samples as usize;
    let iters = iterations as usize;
    let x_mat = slice::from_raw_parts(x_matrix, ns * mdl.n_features);
    let out_lats = slice::from_raw_parts_mut(out_latencies_ms, iters);
    let mut probs = vec![0.0f64; mdl.n_classes];

    let total_t0 = Instant::now();
    for (i, lat_slot) in out_lats.iter_mut().enumerate() {
        let off = (i % ns) * mdl.n_features;
        let row = &x_mat[off..off + mdl.n_features];
        let t0 = Instant::now();
        let _ = mdl.infer_single(row, &mut probs);
        *lat_slot = t0.elapsed().as_secs_f64() * 1000.0;
    }
    *out_total_elapsed_ms = total_t0.elapsed().as_secs_f64() * 1000.0;
    0
}

#[cfg(test)]
mod tests {
    use super::CascadeModel;

    #[test]
    fn verifies_stage1_and_stage2_inference() {
        // Minimal 1-tree RF + 1-tree IF parity check
        let mdl = CascadeModel::from_slices(
            2,
            2,
            &[0],
            &[0, -1, -1],
            &[10.0, 0.0, 0.0],
            &[1, -1, -1],
            &[2, -1, -1],
            &[0.5, 0.5, 0.95, 0.05, 0.1, 0.9],
            &[0],
            &[0, -1, -1],
            &[1.0, 0.0, 0.0],
            &[1, -1, -1],
            &[2, -1, -1],
            &[0.0, 8.0, 2.0],
            &[0.0, 0.0],
            &[1.0, 1.0],
            10.0,
        );
        let mut probs = [0.0f64; 2];
        let (pred_benign, score_benign) = mdl.infer_single(&[1.0, 0.0], &mut probs);
        assert_eq!(pred_benign, 0);
        assert!((probs[0] - 0.95).abs() < 1e-9);
        assert!(score_benign < 0.65);

        let (pred_attack, score_attack) = mdl.infer_single(&[50.0, 0.0], &mut probs);
        assert_eq!(pred_attack, 1);
        assert!(score_attack > 0.85);
    }
}
