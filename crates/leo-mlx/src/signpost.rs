//! Host-side model phases with no serving tick in scope. Names are allowlisted by the native bridge.

use leo_mlx_sys::tp;

/// RAII host interval. Dropping an interval after an error still pairs it.
#[must_use]
pub struct Span(u64);

impl Span {
    #[inline]
    pub fn begin(name: &'static str, rows: u64) -> Self {
        Self(tp::signpost_begin(name, 0, 0, rows))
    }
}

impl Drop for Span {
    #[inline]
    fn drop(&mut self) {
        if self.0 != 0 {
            tp::signpost_end(self.0, 0, 0);
        }
    }
}
