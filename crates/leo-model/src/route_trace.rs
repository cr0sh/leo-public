//! The routed experts of every step, for measurement (`leo-rank bench --route-trace`). Off by default: the decode and
//! verify FFN hooks check one flag and record nothing.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering};

use leo_mlx::Array;

/// One layer's routes of one step.
pub struct RouteRec {
    pub layer: usize,
    pub rows: usize,
    /// i32 [rows · topk], lazy: the router's chosen experts per row.
    pub idx: Array,
}

static ON: AtomicBool = AtomicBool::new(false);

thread_local! {
    static SINK: RefCell<Vec<RouteRec>> = const { RefCell::new(Vec::new()) };
}

/// Turns the recording on or off (off drops nothing already recorded).
pub fn set_route_trace(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

/// Whether the hooks record.
pub(crate) fn enabled() -> bool {
    ON.load(Ordering::Relaxed)
}

/// Records one layer's routes on the calling thread.
pub(crate) fn record(rec: RouteRec) {
    SINK.with(|s| s.borrow_mut().push(rec));
}

/// Takes the calling thread's records, in order.
pub fn take_routes() -> Vec<RouteRec> {
    SINK.with(|s| std::mem::take(&mut *s.borrow_mut()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_models::plain;
    use leo_mlx::Array;
    use leo_tp::Identity;

    struct Guard;

    impl Guard {
        fn on() -> Self {
            let _ = take_routes();
            set_route_trace(true);
            Self
        }
    }

    impl Drop for Guard {
        fn drop(&mut self) {
            set_route_trace(false);
            let _ = take_routes();
        }
    }

    fn bits_f32(a: &Array) -> Vec<u32> {
        a.to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    }

    #[test]
    fn trace_off_records_nothing() {
        let _gpu = leo_mlx::test::gpu_lock();
        let m = plain();
        let comm = Identity::new(1, 2);
        set_route_trace(false);
        let _ = take_routes();

        let mut cache = m.new_cache();
        m.prefill(&[1, 2, 3], &mut cache, &comm).unwrap();
        let logits = m.decode(4, &mut cache, &comm).unwrap();
        leo_mlx::eval(&[&logits.0]).unwrap();
        let (vout, _) = m
            .verify(
                &Array::from_slice(&[5u32], &[1]),
                &Array::from_slice(&[6u32, 7], &[2]),
                &[],
                &mut cache,
                &comm,
            )
            .unwrap();
        leo_mlx::eval(&[&vout.packet]).unwrap();
        assert!(take_routes().is_empty());
    }

    #[test]
    fn decode_three_steps_and_logits_bit_identical() {
        let _gpu = leo_mlx::test::gpu_lock();
        let m = plain();
        let comm = Identity::new(1, 2);
        let n_layers = m.cfg.n_layers();
        let topk = m.cfg.text_config.num_experts_per_tok;
        let n_experts = m.cfg.text_config.n_routed_experts as i32;
        let steps = [10u32, 11, 12];

        // Trace off reference.
        set_route_trace(false);
        let _ = take_routes();
        let mut cache_off = m.new_cache();
        m.prefill(&[1, 2, 3, 4], &mut cache_off, &comm).unwrap();
        let mut logits_off = Vec::with_capacity(steps.len());
        for &tok in &steps {
            let l = m.decode(tok, &mut cache_off, &comm).unwrap();
            logits_off.push(bits_f32(&l.0));
        }
        assert!(take_routes().is_empty());

        // Trace on: prefill must not record; 3 decode steps record 3 * n_layers entries.
        let _guard = Guard::on();
        let mut cache_on = m.new_cache();
        m.prefill(&[1, 2, 3, 4], &mut cache_on, &comm).unwrap();
        assert!(take_routes().is_empty(), "prefill should not record routes");
        let mut logits_on = Vec::with_capacity(steps.len());
        for &tok in &steps {
            let l = m.decode(tok, &mut cache_on, &comm).unwrap();
            logits_on.push(bits_f32(&l.0));
        }
        let routes = take_routes();
        assert_eq!(routes.len(), steps.len() * n_layers);
        for (i, rec) in routes.iter().enumerate() {
            assert_eq!(rec.layer, i % n_layers);
            assert_eq!(rec.rows, 1);
            let ids = rec.idx.to_vec::<i32>().unwrap();
            assert_eq!(ids.len(), topk);
            assert!(
                ids.iter().all(|&id| (0..n_experts).contains(&id)),
                "layer {}: out-of-range expert ids {ids:?}",
                rec.layer
            );
        }
        assert_eq!(logits_on, logits_off, "decode logits changed with trace on");
    }

    #[test]
    fn verify_records_rows_and_logits_bit_identical() {
        let _gpu = leo_mlx::test::gpu_lock();
        let m = plain();
        let comm = Identity::new(1, 2);
        let n_layers = m.cfg.n_layers();
        let topk = m.cfg.text_config.num_experts_per_tok;
        let n_experts = m.cfg.text_config.n_routed_experts as i32;
        let next_main = Array::from_slice(&[15u32], &[1]);
        let drafts = Array::from_slice(&[16u32, 17, 18], &[3]);
        let r = 1 + drafts.shape()[0] as usize;

        set_route_trace(false);
        let _ = take_routes();
        let mut cache_off = m.new_cache();
        m.prefill(&[1, 2, 3, 4], &mut cache_off, &comm).unwrap();
        let (voff, _) = m
            .verify(&next_main, &drafts, &[], &mut cache_off, &comm)
            .unwrap();
        let lp_off = bits_f32(&voff.logprobs);
        assert!(take_routes().is_empty());

        let _guard = Guard::on();
        let mut cache_on = m.new_cache();
        m.prefill(&[1, 2, 3, 4], &mut cache_on, &comm).unwrap();
        assert!(take_routes().is_empty());
        let (von, _) = m
            .verify(&next_main, &drafts, &[], &mut cache_on, &comm)
            .unwrap();
        let lp_on = bits_f32(&von.logprobs);
        let routes = take_routes();
        assert_eq!(routes.len(), n_layers);
        for (l, rec) in routes.iter().enumerate() {
            assert_eq!(rec.layer, l);
            assert_eq!(rec.rows, r);
            let ids = rec.idx.to_vec::<i32>().unwrap();
            assert_eq!(ids.len(), r * topk);
            assert!(
                ids.iter().all(|&id| (0..n_experts).contains(&id)),
                "layer {l}: out-of-range expert ids {ids:?}"
            );
        }
        assert_eq!(lp_on, lp_off, "verify logprobs changed with trace on");
    }
}
