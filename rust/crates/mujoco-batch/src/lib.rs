//! Pure-Rust MuJoCo 4.1+ batched simulation and rollout recorder (`src/batch/` port).

/// Configuration parameters for batched multi-environment simulation (`mjBatchConfig`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BatchConfig {
    /// Worker thread count (`<= 0` selects one thread per logical CPU).
    pub nthread: i32,
    /// Keep one persistent `MjData` per environment instead of one scratch `MjData` per thread.
    pub persistent: bool,
}

#[cfg(test)]
mod tests {
    use super::BatchConfig;

    #[test]
    fn default_batch_config_is_zero_threads_and_scratch_data() {
        let cfg = BatchConfig::default();
        assert_eq!(cfg.nthread, 0);
        assert!(!cfg.persistent);
    }
}
