//! Prompt expansion: each image placeholder token becomes the image's span, and the span's layout says which row
//! takes which embedding.

use crate::{GridPlan, Recipe, VisionError};

/// The reference's token types (`token_types` of `prepare_vl_inputs`), with its values.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(i8)]
pub enum TokenType {
    Text = -1,
    ImageStart = 0,
    Image = 1,
    ImageNewLine = 2,
    ImageEnd = 3,
}

impl TokenType {
    pub fn as_i8(self) -> i8 {
        self as i8
    }

    /// Whether the row belongs to an image span (all four image types, delimiters included): the reference's
    /// `image_mask = token_types >= 0`.
    pub fn is_image(self) -> bool {
        self != TokenType::Text
    }
}

/// What fills one row of an image span.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Slot {
    /// The `image_start` embedding.
    Start,
    /// Row `n` of the aligner's output (`n_llm_h * n_llm_w` rows, row-major).
    Image(u32),
    /// The `image_newline` embedding, after each row of `n_llm_w` image tokens.
    NewLine,
    /// The `image_end` embedding.
    End,
}

impl Slot {
    pub fn token_type(self) -> TokenType {
        match self {
            Slot::Start => TokenType::ImageStart,
            Slot::Image(_) => TokenType::Image,
            Slot::NewLine => TokenType::ImageNewLine,
            Slot::End => TokenType::ImageEnd,
        }
    }
}

/// One image's rows in the expanded prompt: `plan.n_tokens()` contiguous rows from `start`, laid out as
/// `[Start] + ([Image] * n_llm_w + [NewLine]) * n_llm_h + [End]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Span {
    pub start: usize,
    pub plan: GridPlan,
}

impl Span {
    pub fn rows(&self) -> usize {
        self.plan.n_tokens() as usize
    }

    /// What fills the span's row `i` (counted from `start`), or `None` past its end.
    pub fn slot(&self, i: usize) -> Option<Slot> {
        let rows = self.rows();
        if i >= rows {
            return None;
        }
        if i == 0 {
            return Some(Slot::Start);
        }
        if i == rows - 1 {
            return Some(Slot::End);
        }
        let w = self.plan.n_llm_w as usize;
        let (row, col) = ((i - 1) / (w + 1), (i - 1) % (w + 1));
        Some(if col == w {
            Slot::NewLine
        } else {
            Slot::Image((row * w + col) as u32)
        })
    }

    /// The span's rows in order.
    pub fn slots(&self) -> impl Iterator<Item = Slot> + '_ {
        (0..self.rows()).map(|i| self.slot(i).expect("i < rows"))
    }
}

/// A prompt with its image placeholders expanded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Expanded {
    /// The token ids; every span row is `recipe.image_token_id`.
    pub ids: Vec<u32>,
    /// One type per id.
    pub types: Vec<TokenType>,
    /// The images' spans, in prompt order (= image order).
    pub spans: Vec<Span>,
}

impl Expanded {
    /// One flag per id: whether it is an image row ([`TokenType::is_image`]).
    pub fn image_mask(&self) -> Vec<bool> {
        self.types.iter().map(|t| t.is_image()).collect()
    }
}

/// Replaces the `n`-th `recipe.image_token_id` in `ids` with the span of `plans[n]`. The number of placeholders
/// must equal the number of plans.
pub fn expand_placeholders(
    ids: &[u32],
    plans: &[GridPlan],
    recipe: &Recipe,
) -> Result<Expanded, VisionError> {
    let placeholders = ids
        .iter()
        .filter(|&&id| id == recipe.image_token_id)
        .count();
    if placeholders != plans.len() {
        return Err(VisionError::PlaceholderCount {
            placeholders,
            images: plans.len(),
        });
    }
    let len = ids.len() - placeholders + plans.iter().map(|p| p.n_tokens() as usize).sum::<usize>();
    let mut out = Expanded {
        ids: Vec::with_capacity(len),
        types: Vec::with_capacity(len),
        spans: Vec::with_capacity(plans.len()),
    };
    let mut plans = plans.iter();
    for &id in ids {
        if id != recipe.image_token_id {
            out.ids.push(id);
            out.types.push(TokenType::Text);
            continue;
        }
        let span = Span {
            start: out.ids.len(),
            plan: *plans.next().expect("counted above"),
        };
        for slot in span.slots() {
            out.ids.push(recipe.image_token_id);
            out.types.push(slot.token_type());
        }
        out.spans.push(span);
    }
    Ok(out)
}
