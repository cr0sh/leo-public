//! A request's context: its `requests` row and its span, shared by the HTTP handler and the engine. The server
//! and the engine each fill their part of the row; the last clone to drop pushes it, exactly once, whichever side
//! finishes first (a client disconnect included).

use std::cell::RefCell;
use std::sync::{Arc, Mutex};

use tracing::Span;

use crate::rows::{At, RequestRow};

/// The context of one HTTP request. Cheap to clone.
#[derive(Clone)]
pub struct Ctx(Arc<Inner>);

struct Inner {
    row: Mutex<RequestRow>,
    span: Span,
}

impl Drop for Inner {
    fn drop(&mut self) {
        let row = std::mem::take(self.row.get_mut().unwrap_or_else(|e| e.into_inner()));
        crate::rows::push(row);
    }
}

impl Ctx {
    /// A new request: `at` now, its trace id from `span`, the serve mode from `set_context`.
    pub fn new(span: Span, endpoint: &str) -> Ctx {
        let row = RequestRow {
            at: Some(At::now()),
            trace_id: crate::trace_id(&span),
            endpoint: endpoint.to_string(),
            decode_mode: crate::context().decode_mode.clone(),
            throttle: crate::throttle_label(None),
            ..Default::default()
        };
        Ctx(Arc::new(Inner {
            row: Mutex::new(row),
            span,
        }))
    }

    /// Change the row (a short lock; never call `update` or `with_current` from inside `f`).
    pub fn update(&self, f: impl FnOnce(&mut RequestRow)) {
        f(&mut self.0.row.lock().unwrap_or_else(|e| e.into_inner()));
    }

    /// The request's span (the parent of the engine's spans).
    pub fn span(&self) -> &Span {
        &self.0.span
    }

    /// Make this the thread's current request (`current`, `with_current`) until the guard drops.
    pub fn enter(&self) -> Current {
        let prev = CURRENT.with(|c| c.borrow_mut().replace(self.clone()));
        Current {
            prev,
            _not_send: std::marker::PhantomData,
        }
    }
}

thread_local! {
    static CURRENT: RefCell<Option<Ctx>> = const { RefCell::new(None) };
}

/// The guard `Ctx::enter` returns; restores the previous current request on drop. Not Send.
pub struct Current {
    prev: Option<Ctx>,
    _not_send: std::marker::PhantomData<*const ()>,
}

impl Drop for Current {
    fn drop(&mut self) {
        let prev = self.prev.take();
        // The replaced ctx drops outside the borrow (its drop may push the row).
        let _old = CURRENT.with(|c| std::mem::replace(&mut *c.borrow_mut(), prev));
    }
}

/// Change the current request's row; nothing when the thread has no current request (rank 1, tests).
pub fn with_current(f: impl FnOnce(&mut RequestRow)) {
    if let Some(c) = current() {
        c.update(f);
    }
}

/// This thread's current request.
pub fn current() -> Option<Ctx> {
    CURRENT.with(|c| c.borrow().clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows_for(cap: &crate::rows::Capture, id: &str) -> Vec<serde_json::Value> {
        cap.take_table("requests")
            .into_iter()
            .filter(|r| r["request_id"] == id)
            .collect()
    }

    #[test]
    fn last_drop_pushes_once_server_first() {
        let cap = crate::rows::capture();
        let ctx = Ctx::new(Span::none(), "chat_completions");
        ctx.update(|r| r.request_id = "ctxtest/1".into());
        let engine = ctx.clone();
        let t = std::thread::spawn(move || {
            let _g = engine.enter();
            with_current(|r| r.prompt_tokens = 7);
            assert!(current().is_some());
            std::thread::sleep(std::time::Duration::from_millis(50));
            with_current(|r| r.completion_tokens = 3);
        });
        ctx.update(|r| r.http_status = 200);
        drop(ctx);
        assert!(
            rows_for(&cap, "ctxtest/1").is_empty(),
            "the engine still holds it"
        );
        t.join().unwrap();
        let rows = rows_for(&cap, "ctxtest/1");
        assert_eq!(rows.len(), 1);
        let r = &rows[0];
        assert_eq!(
            (r["prompt_tokens"].as_u64(), r["completion_tokens"].as_u64()),
            (Some(7), Some(3))
        );
        assert_eq!(r["http_status"], 200);
        assert_eq!(r["endpoint"], "chat_completions");
        assert_eq!(r["trace_id"], "");
        assert!(current().is_none());
    }

    #[test]
    fn last_drop_pushes_once_engine_first() {
        let cap = crate::rows::capture();
        let ctx = Ctx::new(Span::none(), "completions");
        ctx.update(|r| r.request_id = "ctxtest/2".into());
        let engine = ctx.clone();
        std::thread::spawn(move || {
            let _g = engine.enter();
            with_current(|r| r.finish_reason = "stop".into());
        })
        .join()
        .unwrap();
        assert!(rows_for(&cap, "ctxtest/2").is_empty());
        ctx.update(|r| r.client_disconnect = true);
        drop(ctx);
        let rows = rows_for(&cap, "ctxtest/2");
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["finish_reason"], "stop");
        assert_eq!(rows[0]["client_disconnect"], true);
    }

    #[test]
    fn enter_nests_and_restores() {
        let a = Ctx::new(Span::none(), "a");
        let b = Ctx::new(Span::none(), "b");
        let ga = a.enter();
        {
            let _gb = b.enter();
            with_current(|r| assert_eq!(r.endpoint, "b"));
        }
        with_current(|r| assert_eq!(r.endpoint, "a"));
        drop(ga);
        assert!(current().is_none());
        with_current(|_| panic!("no current request"));
    }
}
