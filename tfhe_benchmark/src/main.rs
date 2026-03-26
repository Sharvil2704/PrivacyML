/// TFHE-rs Neural Network Encrypted Inference Benchmark
/// =====================================================
///
/// Loads trained MLP weights from JSON (exported by nn_benchmark.py),
/// encrypts test inputs with TFHE, runs encrypted inference with
/// plaintext weights, and compares with CKKS results.
///
/// Architecture: 13 → 16 → 8 → 1
/// Activation: ReLU (TFHE supports exact comparison)
/// Weights: plaintext (fixed-point quantized)
/// Inputs: encrypted FheInt16

use serde::Deserialize;
use std::fs;
use std::time::Instant;
use tfhe::prelude::*;
use tfhe::{generate_keys, set_server_key, ConfigBuilder, FheInt16};

// ── Fixed-point config ───────────────────────────────────────────────────────
// Scale floats to integers: multiply by SCALE, clamp to i16 range
const WEIGHT_SCALE: f64 = 64.0;  // weights scaled by 64
const INPUT_SCALE: f64 = 64.0;   // inputs scaled by 64
// After multiply: result is scaled by WEIGHT_SCALE * INPUT_SCALE = 4096
// After summing N products, rescale by dividing by INPUT_SCALE (shift right)
const COMBINED_SCALE: f64 = WEIGHT_SCALE * INPUT_SCALE; // 4096

// ── JSON weight format ──────────────────────────────────────────────────────

#[derive(Deserialize)]
struct ModelExport {
    arch: Vec<usize>,
    weights: Vec<Vec<Vec<f64>>>,
    biases: Vec<Vec<Vec<f64>>>,
    test_inputs: Vec<Vec<f64>>,
    test_labels: Vec<f64>,
    plain_outputs: Vec<f64>,
}

// ── Fixed-point helpers ─────────────────────────────────────────────────────

fn quantize_weight(w: f64) -> i16 {
    (w * WEIGHT_SCALE).round().max(-32768.0).min(32767.0) as i16
}

fn quantize_input(x: f64) -> i16 {
    (x * INPUT_SCALE).round().max(-32768.0).min(32767.0) as i16
}

// ── Main ────────────────────────────────────────────────────────────────────

fn main() {
    println!("╔══════════════════════════════════════════════════════════╗");
    println!("║  TFHE-rs Neural Network — Encrypted Inference Benchmark ║");
    println!("║  Exact integer FHE with ReLU activation                 ║");
    println!("╚══════════════════════════════════════════════════════════╝");
    println!();

    // ── 1. Load weights ─────────────────────────────────────────────────
    println!("── 1 · Load Model Weights ────────────────────────────────────");
    let json_str = fs::read_to_string("weights.json")
        .expect("weights.json not found — run nn_benchmark.py first");
    let model: ModelExport = serde_json::from_str(&json_str).unwrap();

    println!("  Architecture: {:?}", model.arch);
    println!("  Test samples: {}", model.test_inputs.len());
    println!("  Weight scale: {}", WEIGHT_SCALE);
    println!("  Input scale:  {}", INPUT_SCALE);

    // Quantize weights to i16
    let q_weights: Vec<Vec<Vec<i16>>> = model
        .weights
        .iter()
        .map(|layer| {
            layer
                .iter()
                .map(|row| row.iter().map(|&w| quantize_weight(w)).collect())
                .collect()
        })
        .collect();

    let q_biases: Vec<Vec<i16>> = model
        .biases
        .iter()
        .map(|layer| {
            // biases[layer] is [[b0, b1, ...]] (1×N), take first row
            // Biases need to be scaled by COMBINED_SCALE (since they add to products)
            layer[0]
                .iter()
                .map(|&b| (b * COMBINED_SCALE).round().max(-32768.0).min(32767.0) as i16)
                .collect()
        })
        .collect();

    println!(
        "  Layer sizes: {}",
        q_weights
            .iter()
            .enumerate()
            .map(|(i, w)| format!("W{}={}×{}", i + 1, w.len(), w[0].len()))
            .collect::<Vec<_>>()
            .join(", ")
    );
    println!();

    // ── 2. TFHE key generation ──────────────────────────────────────────
    println!("── 2 · TFHE Key Generation ───────────────────────────────────");
    let t0 = Instant::now();
    let config = ConfigBuilder::default().build();
    let (client_key, server_key) = generate_keys(config);
    let keygen_s = t0.elapsed().as_secs_f64();
    println!("  Key generation: {:.2}s", keygen_s);
    set_server_key(server_key);
    println!();

    // ── 3. Run encrypted inference on test samples ──────────────────────
    let n_samples = model.test_inputs.len().min(5); // limit for time
    println!(
        "── 3 · Encrypted Inference ({} samples) ──────────────────────",
        n_samples
    );
    println!("  Architecture: 13 → 16 (ReLU) → 8 (ReLU) → 1");
    println!("  Activation: ReLU (exact via TFHE comparison)");
    println!("  Weights: plaintext (fixed-point i16)");
    println!("  Inputs: encrypted FheInt16");
    println!();

    let mut total_times: Vec<f64> = Vec::new();
    let mut encrypt_times: Vec<f64> = Vec::new();
    let mut layer1_times: Vec<f64> = Vec::new();
    let mut relu1_times: Vec<f64> = Vec::new();
    let mut layer2_times: Vec<f64> = Vec::new();
    let mut relu2_times: Vec<f64> = Vec::new();
    let mut layer3_times: Vec<f64> = Vec::new();
    let mut decrypt_times: Vec<f64> = Vec::new();
    let mut enc_outputs: Vec<i16> = Vec::new();

    let zero_ct = FheInt16::encrypt(0i16, &client_key);

    for sample_idx in 0..n_samples {
        let input = &model.test_inputs[sample_idx];
        println!(
            "  Sample {}/{} (label={})...",
            sample_idx + 1,
            n_samples,
            model.test_labels[sample_idx] as i32
        );
        let t_total = Instant::now();

        // ── Encrypt input ───────────────────────────────────────────────
        let t0 = Instant::now();
        let enc_input: Vec<FheInt16> = input
            .iter()
            .map(|&x| FheInt16::encrypt(quantize_input(x), &client_key))
            .collect();
        let enc_ms = t0.elapsed().as_secs_f64() * 1000.0;
        encrypt_times.push(enc_ms);
        print!("    encrypt={:.0}ms ", enc_ms);

        // ── Layer 1: 13 → 16 (encrypted × clear weights) ───────────────
        let t0 = Instant::now();
        let mut layer1_out: Vec<FheInt16> = Vec::with_capacity(16);
        for j in 0..q_weights[0][0].len() {
            // Accumulate: sum(enc_input[i] * weight[i][j]) + bias[j]
            let mut acc = enc_input[0].clone() * q_weights[0][0][j];
            for i in 1..q_weights[0].len() {
                acc = acc + enc_input[i].clone() * q_weights[0][i][j];
            }
            acc = acc + q_biases[0][j];
            layer1_out.push(acc);
        }
        let l1_ms = t0.elapsed().as_secs_f64() * 1000.0;
        layer1_times.push(l1_ms);
        print!("L1={:.0}ms ", l1_ms);

        // ── ReLU activation (exact via TFHE comparison) ─────────────────
        let t0 = Instant::now();
        let mut layer1_act: Vec<FheInt16> = Vec::with_capacity(16);
        for v in &layer1_out {
            layer1_act.push(v.max(&zero_ct));
        }
        let r1_ms = t0.elapsed().as_secs_f64() * 1000.0;
        relu1_times.push(r1_ms);
        print!("ReLU1={:.0}ms ", r1_ms);

        // ── Layer 2: 16 → 8 ────────────────────────────────────────────
        let t0 = Instant::now();
        let mut layer2_out: Vec<FheInt16> = Vec::with_capacity(8);
        for j in 0..q_weights[1][0].len() {
            let mut acc = layer1_act[0].clone() * q_weights[1][0][j];
            for i in 1..q_weights[1].len() {
                acc = acc + layer1_act[i].clone() * q_weights[1][i][j];
            }
            acc = acc + q_biases[1][j];
            layer2_out.push(acc);
        }
        let l2_ms = t0.elapsed().as_secs_f64() * 1000.0;
        layer2_times.push(l2_ms);
        print!("L2={:.0}ms ", l2_ms);

        // ── ReLU activation ────────────────────────────────────────────
        let t0 = Instant::now();
        let mut layer2_act: Vec<FheInt16> = Vec::with_capacity(8);
        for v in &layer2_out {
            layer2_act.push(v.max(&zero_ct));
        }
        let r2_ms = t0.elapsed().as_secs_f64() * 1000.0;
        relu2_times.push(r2_ms);
        print!("ReLU2={:.0}ms ", r2_ms);

        // ── Layer 3: 8 → 1 ─────────────────────────────────────────────
        let t0 = Instant::now();
        let mut output = layer2_act[0].clone() * q_weights[2][0][0];
        for i in 1..q_weights[2].len() {
            output = output + layer2_act[i].clone() * q_weights[2][i][0];
        }
        output = output + q_biases[2][0];
        let l3_ms = t0.elapsed().as_secs_f64() * 1000.0;
        layer3_times.push(l3_ms);
        print!("L3={:.0}ms ", l3_ms);

        // ── Decrypt ────────────────────────────────────────────────────
        let t0 = Instant::now();
        let dec: i16 = output.decrypt(&client_key);
        let dec_ms = t0.elapsed().as_secs_f64() * 1000.0;
        decrypt_times.push(dec_ms);

        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        total_times.push(total_ms);

        println!("dec={:.0}ms  TOTAL={:.0}ms  out={}", dec_ms, total_ms, dec);
        enc_outputs.push(dec);
    }

    // ── 4. Results ──────────────────────────────────────────────────────
    println!();
    println!("── 4 · Results ─────────────────────────────────────────────────");

    let avg = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;

    println!("  ┌──────────────────────────────────────────────────────┐");
    println!("  │ TFHE-rs Encrypted Inference Timings                  │");
    println!("  ├──────────────────────────────────────────────────────┤");
    println!(
        "  │ Mean total per sample: {:>10.0} ms ({:.1}s)         │",
        avg(&total_times),
        avg(&total_times) / 1000.0
    );
    println!(
        "  │   Encrypt inputs:     {:>10.0} ms                  │",
        avg(&encrypt_times)
    );
    println!(
        "  │   Layer 1 (13→16):    {:>10.0} ms                  │",
        avg(&layer1_times)
    );
    println!(
        "  │   ReLU 1 (16 units):  {:>10.0} ms                  │",
        avg(&relu1_times)
    );
    println!(
        "  │   Layer 2 (16→8):     {:>10.0} ms                  │",
        avg(&layer2_times)
    );
    println!(
        "  │   ReLU 2 (8 units):   {:>10.0} ms                  │",
        avg(&relu2_times)
    );
    println!(
        "  │   Layer 3 (8→1):      {:>10.0} ms                  │",
        avg(&layer3_times)
    );
    println!(
        "  │   Decrypt output:     {:>10.0} ms                  │",
        avg(&decrypt_times)
    );
    println!("  ├──────────────────────────────────────────────────────┤");

    // Predictions (positive if output > 0)
    let tfhe_preds: Vec<f64> = enc_outputs
        .iter()
        .map(|&v| if v > 0 { 1.0 } else { 0.0 })
        .collect();
    let correct = tfhe_preds
        .iter()
        .zip(model.test_labels.iter())
        .filter(|(&p, &l)| p == l)
        .count();
    let tfhe_acc = correct as f64 / n_samples as f64;

    println!(
        "  │ TFHE accuracy:        {:>10.2}%                    │",
        tfhe_acc * 100.0
    );
    println!(
        "  │ Samples tested:       {:>10}                      │",
        n_samples
    );
    println!("  └──────────────────────────────────────────────────────┘");
    println!();

    // ── 5. Comparison table ─────────────────────────────────────────────
    println!("╔══════════════════════════════════════════════════════════════╗");
    println!("║           CKKS vs TFHE-rs — Neural Network Inference        ║");
    println!("╠══════════════════════════════════════════════════════════════╣");
    println!("║  Metric                │ CKKS            │ TFHE-rs          ║");
    println!("╟────────────────────────┼─────────────────┼──────────────────╢");
    println!(
        "║  Total per sample      │ (from Python)   │ {:>10.0} ms     ║",
        avg(&total_times)
    );
    println!(
        "║  Encrypt inputs        │ (from Python)   │ {:>10.0} ms     ║",
        avg(&encrypt_times)
    );
    println!(
        "║  Layer 1 (13→16)       │ (from Python)   │ {:>10.0} ms     ║",
        avg(&layer1_times)
    );
    println!(
        "║  Activation            │ x² (approx)     │ ReLU (exact)     ║"
    );
    println!(
        "║  Layer 2 (16→8)        │ (from Python)   │ {:>10.0} ms     ║",
        avg(&layer2_times)
    );
    println!(
        "║  Layer 3 (8→1)         │ (from Python)   │ {:>10.0} ms     ║",
        avg(&layer3_times)
    );
    println!(
        "║  Decrypt output        │ (from Python)   │ {:>10.0} ms     ║",
        avg(&decrypt_times)
    );
    println!(
        "║  Accuracy              │ (from Python)   │ {:>10.1}%       ║",
        tfhe_acc * 100.0
    );
    println!("║  Arithmetic            │ Approximate     │ Exact            ║");
    println!("║  Supported activations │ Polynomial only │ Any (ReLU, etc)  ║");
    println!("╠══════════════════════════════════════════════════════════════╣");
    println!("║  Run nn_benchmark.py to see CKKS numbers side-by-side       ║");
    println!("╚══════════════════════════════════════════════════════════════╝");
}
