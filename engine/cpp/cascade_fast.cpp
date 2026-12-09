#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

struct alignas(64) RFNode {
    double threshold;
    int32_t feature;
    int32_t left;
    int32_t right;
    int32_t prob_offset;
};

struct alignas(32) IFNode {
    double threshold;
    double depth;
    int32_t feature;
    int32_t left;
    int32_t right;
};

struct CascadeModel {
    int n_features;
    int n_classes;
    int n_rf_trees;
    int n_if_trees;
    double c_max;

    std::vector<int32_t> rf_roots;
    std::vector<RFNode> rf_nodes;
    std::vector<double> rf_probs;

    std::vector<int32_t> if_roots;
    std::vector<IFNode> if_nodes;
    std::vector<double> scaler_center;
    std::vector<double> scaler_scale;
};

inline void infer_single(
    const CascadeModel* mdl,
    const double* __restrict x,
    double* __restrict agg_probs,
    int* __restrict out_pred_idx,
    double* __restrict out_if_score
) {
    const int n_cls = mdl->n_classes;
    const int n_rf = mdl->n_rf_trees;
    const int n_feat = mdl->n_features;

    for (int k = 0; k < n_cls; ++k) {
        agg_probs[k] = 0.0;
    }

    const RFNode* __restrict rf_nodes = mdl->rf_nodes.data();
    const double* __restrict rf_probs = mdl->rf_probs.data();
    const int32_t* __restrict rf_roots = mdl->rf_roots.data();

    for (int t = 0; t < n_rf; ++t) {
        int32_t nid = rf_roots[t];
        while (rf_nodes[nid].left != -1) {
            const RFNode& node = rf_nodes[nid];
            nid = (x[node.feature] <= node.threshold) ? node.left : node.right;
        }
        const double* __restrict leaf_p = rf_probs + rf_nodes[nid].prob_offset;
        for (int k = 0; k < n_cls; ++k) {
            agg_probs[k] += leaf_p[k];
        }
    }

    const double inv_rf = 1.0 / static_cast<double>(n_rf);
    int best_idx = 0;
    double best_prob = -1.0;
    for (int k = 0; k < n_cls; ++k) {
        const double p = agg_probs[k] * inv_rf;
        agg_probs[k] = p;
        if (p > best_prob) {
            best_prob = p;
            best_idx = k;
        }
    }
    *out_pred_idx = best_idx;

    // Stage 2 transform: log1p(max(0, x)) + RobustScaler
    double z_stack[64];
    double* z = (n_feat <= 64) ? z_stack : new double[n_feat];
    const double* __restrict centers = mdl->scaler_center.data();
    const double* __restrict scales = mdl->scaler_scale.data();
    for (int i = 0; i < n_feat; ++i) {
        const double v = (x[i] > 0.0) ? x[i] : 0.0;
        z[i] = (std::log1p(v) - centers[i]) / scales[i];
    }

    double total_depth = 0.0;
    const IFNode* __restrict if_nodes = mdl->if_nodes.data();
    const int32_t* __restrict if_roots = mdl->if_roots.data();
    const int n_if = mdl->n_if_trees;

    for (int t = 0; t < n_if; ++t) {
        int32_t nid = if_roots[t];
        while (if_nodes[nid].left != -1) {
            const IFNode& node = if_nodes[nid];
            nid = (z[node.feature] <= node.threshold) ? node.left : node.right;
        }
        total_depth += if_nodes[nid].depth;
    }

    if (z != z_stack) {
        delete[] z;
    }

    const double mean_depth = total_depth / static_cast<double>(n_if);
    *out_if_score = std::exp2(-mean_depth / mdl->c_max);
}

}  // namespace

extern "C" {

void* cascade_create(
    int n_features,
    int n_classes,
    int n_rf_trees,
    const int32_t* rf_roots,
    int n_rf_nodes,
    const int32_t* rf_feat,
    const double* rf_thresh,
    const int32_t* rf_left,
    const int32_t* rf_right,
    const double* rf_probs_flat,
    int n_if_trees,
    const int32_t* if_roots,
    int n_if_nodes,
    const int32_t* if_feat,
    const double* if_thresh,
    const int32_t* if_left,
    const int32_t* if_right,
    const double* if_depth,
    const double* scaler_center,
    const double* scaler_scale,
    double c_max
) {
    auto* mdl = new CascadeModel();
    mdl->n_features = n_features;
    mdl->n_classes = n_classes;
    mdl->n_rf_trees = n_rf_trees;
    mdl->n_if_trees = n_if_trees;
    mdl->c_max = c_max;

    mdl->rf_roots.assign(rf_roots, rf_roots + n_rf_trees);
    mdl->rf_nodes.resize(n_rf_nodes);
    for (int i = 0; i < n_rf_nodes; ++i) {
        mdl->rf_nodes[i] = RFNode{rf_thresh[i], rf_feat[i], rf_left[i], rf_right[i], i * n_classes};
    }
    mdl->rf_probs.assign(rf_probs_flat, rf_probs_flat + static_cast<size_t>(n_rf_nodes) * n_classes);

    mdl->if_roots.assign(if_roots, if_roots + n_if_trees);
    mdl->if_nodes.resize(n_if_nodes);
    for (int i = 0; i < n_if_nodes; ++i) {
        mdl->if_nodes[i] = IFNode{if_thresh[i], if_depth[i], if_feat[i], if_left[i], if_right[i]};
    }
    mdl->scaler_center.assign(scaler_center, scaler_center + n_features);
    mdl->scaler_scale.assign(scaler_scale, scaler_scale + n_features);
    return static_cast<void*>(mdl);
}

void cascade_free(void* handle) {
    delete static_cast<CascadeModel*>(handle);
}

const char* cascade_engine_name() {
    return "C++17 (-O3) Native Flat-Tree Engine";
}

int cascade_infer(
    const void* handle,
    const double* x_vec,
    double* out_probs,
    int* out_rf_pred_idx,
    double* out_if_score,
    double* out_latency_ms
) {
    if (!handle || !x_vec || !out_probs || !out_rf_pred_idx || !out_if_score || !out_latency_ms) {
        return -1;
    }
    const auto* mdl = static_cast<const CascadeModel*>(handle);
    const auto t0 = std::chrono::steady_clock::now();
    infer_single(mdl, x_vec, out_probs, out_rf_pred_idx, out_if_score);
    const auto t1 = std::chrono::steady_clock::now();
    *out_latency_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return 0;
}

int cascade_benchmark(
    const void* handle,
    int n_samples,
    const double* x_matrix,
    int iterations,
    double* out_latencies_ms,
    double* out_total_elapsed_ms
) {
    if (!handle || !x_matrix || n_samples <= 0 || iterations <= 0 || !out_latencies_ms || !out_total_elapsed_ms) {
        return -1;
    }
    const auto* mdl = static_cast<const CascadeModel*>(handle);
    std::vector<double> tmp_probs(mdl->n_classes, 0.0);
    int tmp_pred = 0;
    double tmp_score = 0.0;

    const auto total_t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iterations; ++i) {
        const double* row = x_matrix + static_cast<size_t>(i % n_samples) * mdl->n_features;
        const auto t0 = std::chrono::steady_clock::now();
        infer_single(mdl, row, tmp_probs.data(), &tmp_pred, &tmp_score);
        const auto t1 = std::chrono::steady_clock::now();
        out_latencies_ms[i] = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    const auto total_t1 = std::chrono::steady_clock::now();
    *out_total_elapsed_ms = std::chrono::duration<double, std::milli>(total_t1 - total_t0).count();
    return 0;
}

}  // extern "C"
