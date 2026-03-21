use anyhow::{Context, Result};
use candle_core::{Device, Tensor};
use candle_transformers::models::quantized_llama::ModelWeights;

/// Score each token by its surprisal (-log_prob) using the model's next-token predictions.
pub fn compute_surprisals(
    model: &mut ModelWeights,
    token_ids: &[u32],
    device: &Device,
) -> Result<Vec<f32>> {
    let n = token_ids.len();
    let mut surprisals = vec![f32::INFINITY; n]; // token 0 always kept

    if n <= 1 {
        return Ok(surprisals);
    }

    // Process tokens one at a time for autoregressive scoring.
    // candle's ModelWeights maintains an internal KV-cache: each forward()
    // call appends new K/V vectors and attends over all prior positions,
    // avoiding redundant recomputation.
    for i in 0..n - 1 {
        let input = Tensor::new(&[token_ids[i]], device)
            .context("Failed to create input tensor")?
            .unsqueeze(0)?;

        let logits = model
            .forward(&input, i)
            .context("Model forward pass failed")?;

        // logits shape: (1, vocab_size) — flatten to 1D
        let logits = logits.flatten_all()?;
        let log_probs =
            candle_nn::ops::log_softmax(&logits, 0).context("Failed to compute log-softmax")?;
        let log_probs_vec: Vec<f32> = log_probs.to_vec1()?;

        let next_tok = token_ids[i + 1] as usize;
        if next_tok >= log_probs_vec.len() {
            anyhow::bail!(
                "Token ID {} at position {} exceeds vocabulary size {} -- tokenizer/model mismatch?",
                next_tok,
                i + 1,
                log_probs_vec.len()
            );
        }
        surprisals[i + 1] = -log_probs_vec[next_tok];
    }

    Ok(surprisals)
}

/// Select which token indices to keep based on surprisal scores and a keep ratio.
pub fn select_tokens(surprisals: &[f32], keep_ratio: f32) -> Vec<usize> {
    let n = surprisals.len();
    if keep_ratio >= 1.0 {
        return (0..n).collect();
    }
    if keep_ratio <= 0.0 {
        return vec![0];
    }

    let keep_count = ((n as f32) * keep_ratio).ceil() as usize;
    let keep_count = keep_count.clamp(1, n);

    // Sort indices by surprisal descending, keep top keep_count
    let mut indexed: Vec<(usize, f32)> = surprisals.iter().copied().enumerate().collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

    let mut kept: Vec<usize> = indexed.iter().take(keep_count).map(|(i, _)| *i).collect();
    kept.sort_unstable(); // restore original order
    kept
}

/// Auto mode: find the natural elbow in the sorted surprisal distribution.
///
/// Sorts finite surprisals ascending, computes the discrete second derivative,
/// and picks the index where it peaks — the boundary between redundant and
/// informative tokens. Returns a keep_ratio clamped to [0.3, 1.0].
pub fn elbow_keep_ratio(surprisals: &[f32]) -> f32 {
    let mut sorted: Vec<f32> = surprisals
        .iter()
        .copied()
        .filter(|s| s.is_finite())
        .collect();
    if sorted.len() < 3 {
        return 1.0;
    }
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let n = sorted.len();

    // Second derivative: d2[i] = sorted[i+1] - 2*sorted[i] + sorted[i-1]
    // Peak in d2 = sharpest upward bend = elbow
    let mut max_d2 = f32::NEG_INFINITY;
    let mut elbow_idx = n / 2;
    for i in 1..n - 1 {
        let d2 = sorted[i + 1] - 2.0 * sorted[i] + sorted[i - 1];
        if d2 > max_d2 {
            max_d2 = d2;
            elbow_idx = i;
        }
    }

    let threshold = sorted[elbow_idx];
    let keep_count = surprisals.iter().filter(|&&s| s >= threshold).count();
    (keep_count as f32 / surprisals.len() as f32).clamp(0.3, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn select_tokens_keep_all() {
        let surprisals = vec![1.0, 2.0, 3.0, 4.0];
        assert_eq!(select_tokens(&surprisals, 1.0), vec![0, 1, 2, 3]);
    }

    #[test]
    fn select_tokens_keep_none_returns_first() {
        let surprisals = vec![1.0, 2.0, 3.0];
        let result = select_tokens(&surprisals, 0.0);
        assert_eq!(result, vec![0]);
    }

    #[test]
    fn select_tokens_keeps_highest_surprisal() {
        let surprisals = vec![1.0, 3.0, 10.0, 2.0];
        let result = select_tokens(&surprisals, 0.25);
        assert!(result.contains(&2));
    }

    #[test]
    fn select_tokens_preserves_order() {
        let surprisals = vec![1.0, 5.0, 2.0, 4.0];
        let result = select_tokens(&surprisals, 0.5);
        assert!(result.windows(2).all(|w| w[0] < w[1]));
    }

    #[test]
    fn select_tokens_single() {
        let surprisals = vec![5.0];
        assert_eq!(select_tokens(&surprisals, 0.5), vec![0]);
    }

    #[test]
    fn select_tokens_known_inputs_outputs() {
        let surprisals = vec![1.0, 8.0, 2.0, 7.0, 9.0];
        let kept = select_tokens(&surprisals, 0.6);
        assert_eq!(kept, vec![1, 3, 4]);
    }

    #[test]
    fn select_tokens_half_preserves_order() {
        let surprisals = vec![3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0];
        let kept = select_tokens(&surprisals, 0.5);
        for w in kept.windows(2) {
            assert!(w[0] < w[1], "Order not preserved: {:?}", kept);
        }
        assert_eq!(kept, vec![2, 4, 5, 7]);
    }

    #[test]
    fn elbow_keep_ratio_too_few_tokens() {
        assert_eq!(elbow_keep_ratio(&[1.0, 2.0]), 1.0);
        assert_eq!(elbow_keep_ratio(&[]), 1.0);
    }

    #[test]
    fn elbow_keep_ratio_returns_valid_range() {
        let surprisals = vec![0.1, 0.2, 0.3, 0.5, 1.0, 5.0, 10.0, 50.0];
        let ratio = elbow_keep_ratio(&surprisals);
        assert!(ratio >= 0.3 && ratio <= 1.0, "ratio was {ratio}");
    }

    #[test]
    fn elbow_keep_ratio_filters_infinity() {
        let surprisals = vec![f32::INFINITY, 0.5, 1.0, 2.0, 5.0];
        let ratio = elbow_keep_ratio(&surprisals);
        assert!(ratio >= 0.3 && ratio <= 1.0);
    }

    #[test]
    fn elbow_keep_ratio_simple_distribution() {
        let surprisals = vec![0.1, 0.1, 0.1, 0.1, 0.2, 0.2, 5.0, 10.0, 50.0];
        let ratio = elbow_keep_ratio(&surprisals);
        assert!(ratio >= 0.3 && ratio <= 1.0, "ratio was {ratio}");
        assert!(ratio < 1.0, "should not keep everything");
    }
}
