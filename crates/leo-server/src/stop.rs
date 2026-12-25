//! Stop-string matching over a text stream. Text that could still turn into a stop string is held back.

pub struct StopMatcher {
    stops: Vec<String>,
    pending: String,
}

impl StopMatcher {
    pub fn new(stops: Vec<String>) -> Self {
        Self {
            stops,
            pending: String::new(),
        }
    }

    /// Feed text; returns `(text safe to emit, whether a stop string was found)`. After a hit the
    /// text before the stop string is returned and everything else is dropped.
    pub fn push(&mut self, text: &str) -> (String, bool) {
        self.pending.push_str(text);
        let hit = self
            .stops
            .iter()
            .filter_map(|s| self.pending.find(s.as_str()))
            .min();
        if let Some(pos) = hit {
            let out = self.pending[..pos].to_string();
            self.pending.clear();
            return (out, true);
        }
        // Hold back the longest suffix that is a proper prefix of some stop string.
        let mut keep = 0;
        for s in &self.stops {
            for (i, _) in s.char_indices().skip(1) {
                if self.pending.ends_with(&s[..i]) {
                    keep = keep.max(i);
                }
            }
        }
        let cut = self.pending.len() - keep;
        let out = self.pending[..cut].to_string();
        self.pending.drain(..cut);
        (out, false)
    }

    /// End of stream without a hit: release the held-back text.
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(stops: &[&str], chunks: &[&str]) -> (String, bool) {
        let mut m = StopMatcher::new(stops.iter().map(|s| s.to_string()).collect());
        let mut out = String::new();
        for c in chunks {
            let (t, hit) = m.push(c);
            out += &t;
            if hit {
                return (out, true);
            }
        }
        out += &m.finish();
        (out, false)
    }

    #[test]
    fn plain_passthrough() {
        assert_eq!(run(&["END"], &["ab", "cd"]), ("abcd".into(), false));
    }

    #[test]
    fn hit_split_across_chunks() {
        assert_eq!(run(&["END"], &["abE", "N", "Dxyz"]), ("ab".into(), true));
    }

    #[test]
    fn partial_prefix_released_at_end() {
        assert_eq!(run(&["END"], &["abEN"]), ("abEN".into(), false));
    }

    #[test]
    fn false_start_is_released() {
        assert_eq!(run(&["END"], &["aE", "xb"]), ("aExb".into(), false));
    }

    #[test]
    fn earliest_stop_wins_and_multibyte() {
        assert_eq!(run(&["é!", "b"], &["aé", "x", "b"]), ("aéx".into(), true));
        assert_eq!(run(&["zz", "é!"], &["aé!zz"]), ("a".into(), true));
    }
}
