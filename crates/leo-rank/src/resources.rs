//! Background resource observations, never on the model thread.

use leo_weights::WeightSource;

use crate::prefix::Flusher;

/// Starts the per-rank sampler after the store has opened.
pub fn start(weights: &dyn WeightSource, store: Option<Flusher>) {
    let interval = leo_obs::config::ObsConfig::load()
        .unwrap_or_default()
        .resources_interval();
    leo_obs::resources::start(interval, probe(weights, store));
}

/// Fills a sample. `weights` are read here once and not retained.
fn probe(weights: &dyn WeightSource, store: Option<Flusher>) -> leo_obs::resources::Probe {
    let segment_bytes = weights.segment_bytes();
    Box::new(move |row| {
        row.mlx_active = Some(leo_mlx::memory::active() as u64);
        row.mlx_cache = Some(leo_mlx::memory::cache() as u64);
        row.mlx_peak = Some(leo_mlx::memory::peak() as u64);
        row.iogpu_in_use = leo_obs::sys::iogpu_in_use();
        row.sys_available = Some(leo_shm::holder::available_bytes());
        row.segment_bytes = segment_bytes;
        if let Some(store) = &store {
            let s = store.stats();
            row.prefix_mem_bytes = Some(s.memory.bytes);
            row.prefix_mem_blocks = Some(s.memory.blocks);
            row.prefix_ssd_bytes = Some(s.ssd.bytes);
            row.prefix_ssd_blocks = Some(s.ssd.blocks);
            row.ssd_free_bytes = store.free_bytes();
            row.inserts = Some(s.inserts);
            row.mem_evictions = Some(s.mem_evictions);
            row.mem_evicted_bytes = Some(s.mem_evicted_bytes);
            row.ssd_evictions = Some(s.ssd_evictions);
            row.ssd_evicted_bytes = Some(s.ssd_evicted_bytes);
            row.ssd_write_bytes = Some(s.write_bytes);
            row.ssd_writes = Some(s.writes);
            row.ssd_write_ms = Some(s.write_ms);
            row.ssd_write_skips = Some(s.write_skips);
            row.pending = Some(s.pending);
            row.prefix_dirty_bytes = Some(s.pending_bytes);
            row.prefix_spilled_bytes = Some(s.spilled_bytes);
            row.ssd_retrying = Some(s.retrying);
            row.ssd_spill_drops = Some(s.spill_drops);
            row.ssd_spill_dropped_bytes = Some(s.spill_dropped_bytes);
            row.ssd_reopened_blocks = Some(s.reopened_blocks);
            row.ssd_reopened_hits = Some(s.reopened_hits);
            row.ssd_startup_files = Some(s.startup.files);
            row.ssd_startup_compatible = Some(s.startup.compatible);
            row.ssd_index_ms = s.startup.index_ms;
            row.ssd_invalid_build = Some(s.invalid.build);
            row.ssd_invalid_foreign = Some(s.invalid.foreign() - s.invalid.build);
            row.ssd_invalid_damaged = Some(s.invalid.damaged);
        }
    })
}

#[cfg(test)]
mod tests {
    use leo_mlx::Array;

    use super::*;

    /// Weights whose segment has this size (None: files).
    struct Weights(Option<u64>);

    impl WeightSource for Weights {
        fn get(&self, name: &str) -> anyhow::Result<Array> {
            anyhow::bail!("{name}: the probe loads no weight")
        }

        fn layout_sha(&self) -> [u8; 32] {
            [0; 32]
        }

        fn segment_bytes(&self) -> Option<u64> {
            self.0
        }
    }

    /// The row's `segment_bytes` is the loaded weights' (what they report under a lease: leo-weights' `leased` tests).
    #[test]
    fn a_sample_has_the_size_of_the_weights_segment() {
        for bytes in [Some(160_000_000_000), None] {
            let row = leo_obs::resources::sample(
                "interval",
                String::new(),
                &*probe(&Weights(bytes), None),
            );
            assert_eq!(row.segment_bytes, bytes);
        }
    }
}
