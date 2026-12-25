//! Segment and checkpoint keys: a sha256 chain over tokens and image identities, seeded by a domain hash of everything
//! that makes two caches comparable. Only full blocks advance the chain.

use std::path::{Path, PathBuf};

use leo_model::PREFIX_UNIT;
use sha2::{Digest, Sha256};

/// The block file format and key scheme version. Bump it whenever the block bytes or the file layout change.
pub const FORMAT_VERSION: u32 = 3;

/// A text block's key: `sha256(previous key ‖ tokens as u32 LE)`, seeded by [`Domain::sha`].
/// Blocks containing image starts also include a framed digest of those starts.
pub type Key = [u8; 32];

/// The identity of one generation of a block, independent of rank and token key.
pub type StateId = [u8; 32];

/// The parent of the first block in a chain.
pub const ROOT_STATE_ID: StateId = [0; 32];

pub fn state_id(parent: StateId, payload: &[u8]) -> StateId {
    let mut h = Sha256::new();
    h.update(parent);
    h.update(payload);
    h.finalize().into()
}

/// What makes blocks of two runs interchangeable: the same weights layout, config, build (numerics), block size
/// and TP position. Each field also goes into every block file's header.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Domain {
    /// The weights layout sha (`Weights::layout_sha`).
    pub layout_sha: [u8; 32],
    /// The model config's sha.
    pub config_sha: [u8; 32],
    /// The executable's sha (`rank::build_id`, decoded from hex).
    pub build_id: [u8; 32],
    /// Tokens per block (B).
    pub block: u32,
    /// TP rank and size.
    pub rank: u32,
    pub size: u32,
}

impl Domain {
    /// `sha256("leo-prefix" ‖ FORMAT_VERSION ‖ layout ‖ config ‖ build ‖ B ‖ rank ‖ size)`, integers u32 LE.
    pub fn sha(&self) -> [u8; 32] {
        let mut h = Sha256::new();
        h.update(b"leo-prefix");
        h.update(FORMAT_VERSION.to_le_bytes());
        h.update(self.layout_sha);
        h.update(self.config_sha);
        h.update(self.build_id);
        h.update(self.block.to_le_bytes());
        h.update(self.rank.to_le_bytes());
        h.update(self.size.to_le_bytes());
        h.finalize().into()
    }

    /// This rank's block directory under `root` (the data dir's `prefix-cache`): `<layout sha hex>/rank<r>`.
    pub fn dir(&self, root: &Path) -> PathBuf {
        root.join(hex::encode(self.layout_sha))
            .join(format!("rank{}", self.rank))
    }
}

/// One image occurrence, even when its placeholders span multiple blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageIdentity {
    /// Zero-based absolute position of the first token affected by this image.
    pub position: usize,
    /// Stable digest supplied by the caller, covering image content and preprocessing/model version.
    pub digest: [u8; 32],
}

/// Incremental within one block. Snapshotting a checkpoint never changes the state for the next unit.
struct SegmentHash {
    tokens: Sha256,
    images: Option<Sha256>,
}

impl SegmentHash {
    fn new(prev: Key) -> Self {
        Self {
            tokens: Sha256::new_with_prefix(prev),
            images: None,
        }
    }

    fn extend(&mut self, tokens: &[u32], end: usize, remaining: &mut &[ImageIdentity]) -> Key {
        for t in tokens {
            self.tokens.update(t.to_le_bytes());
        }
        while let Some((image, rest)) = remaining.split_first() {
            if image.position >= end {
                break;
            }
            let h = self
                .images
                .get_or_insert_with(|| Sha256::new_with_prefix(b"leo-prefix-images-v1"));
            h.update((image.position as u64).to_le_bytes());
            h.update(image.digest);
            *remaining = rest;
        }
        let mut key = self.tokens.clone();
        if let Some(images) = &self.images {
            // Fixed-width records above; this 33-byte suffix cannot be a sequence of u32 tokens.
            key.update([1]);
            key.update(images.clone().finalize());
        }
        key.finalize().into()
    }
}

fn check_order(images: &[ImageIdentity]) {
    assert!(
        images.is_sorted_by_key(|image| image.position),
        "images must be in token order"
    );
}

/// The keys of `ctx`'s full blocks: `ctx.len() / B` of them, key k covering `ctx[..(k + 1) * B]`.
pub fn chain_keys(domain: &Domain, ctx: &[u32]) -> Vec<Key> {
    chain_keys_with_images(domain, ctx, &[])
}

/// Like [`chain_keys`], with images in nondecreasing position order (ties retain input order).
/// Pass the whole image list even for a prefix slice: only starts strictly before each endpoint
/// count. A start enters its block once and is inherited through the chain thereafter.
pub fn chain_keys_with_images(
    domain: &Domain,
    ctx: &[u32],
    mut images: &[ImageIdentity],
) -> Vec<Key> {
    check_order(images);
    let b = domain.block as usize;
    assert!(b > 0, "block size 0");
    let mut prev = domain.sha();
    ctx.chunks_exact(b)
        .enumerate()
        .map(|(i, block)| {
            prev = SegmentHash::new(prev).extend(block, (i + 1) * b, &mut images);
            prev
        })
        .collect()
}

/// Checkpoints of one segment in increasing token order. Pass `None` for the first segment or the previous
/// full block's key otherwise. A trailing partial unit is ignored. The endpoint of a full block equals its
/// [`chain_keys`] key in this domain.
pub fn checkpoint_keys(domain: &Domain, prev_key: Option<Key>, tokens: &[u32]) -> Vec<Key> {
    checkpoint_keys_with_images(domain, prev_key, 0, tokens, &[])
}

/// Like [`checkpoint_keys`], with the same ordered list as [`chain_keys_with_images`].
/// `start` is the absolute block start; earlier images are already in `prev_key` and later
/// ones outside the complete units are ignored. For replay or extension of a partial block,
/// rehash from its start (not the replay window or a checkpoint) with the previous full key.
pub fn checkpoint_keys_with_images(
    domain: &Domain,
    prev_key: Option<Key>,
    start: usize,
    tokens: &[u32],
    images: &[ImageIdentity],
) -> Vec<Key> {
    check_order(images);
    if !images.is_empty() {
        assert!(
            start.is_multiple_of(domain.block as usize),
            "unaligned block start"
        );
        assert_eq!(
            start == 0,
            prev_key.is_none(),
            "missing or unexpected previous key"
        );
    }
    let mut remaining = &images[images.partition_point(|image| image.position < start)..];
    assert!(
        tokens.len() <= domain.block as usize,
        "checkpoint keys span one block"
    );
    let mut h = SegmentHash::new(prev_key.unwrap_or_else(|| domain.sha()));
    tokens
        .as_chunks::<PREFIX_UNIT>()
        .0
        .iter()
        .enumerate()
        .map(|(i, unit)| h.extend(unit, start + (i + 1) * PREFIX_UNIT, &mut remaining))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn domain() -> Domain {
        Domain {
            layout_sha: [1; 32],
            config_sha: [2; 32],
            build_id: [3; 32],
            block: 4,
            rank: 0,
            size: 2,
        }
    }

    fn image(position: usize, id: u8) -> ImageIdentity {
        ImageIdentity {
            position,
            digest: [id; 32],
        }
    }

    #[test]
    fn text_and_unaffected_keys_keep_the_original_byte_encoding() {
        let b = 2 * PREFIX_UNIT;
        let d = Domain {
            block: b as u32,
            ..domain()
        };
        let tokens: Vec<u32> = (0..2 * b as u32).map(|i| u32::MAX - i).collect();
        let future = [image(tokens.len(), 1)];
        let mut prev = None;
        let mut expected = Vec::new();
        for (i, block) in tokens.chunks_exact(b).enumerate() {
            let mut h = Sha256::new();
            h.update(prev.unwrap_or_else(|| d.sha()));
            let mut checkpoints = Vec::<Key>::new();
            for unit in block.as_chunks::<PREFIX_UNIT>().0 {
                for token in unit {
                    h.update(token.to_le_bytes());
                }
                checkpoints.push(h.clone().finalize().into());
            }
            assert_eq!(checkpoint_keys(&d, prev, block), checkpoints);
            assert_eq!(
                checkpoint_keys_with_images(&d, prev, i * b, block, &future),
                checkpoints
            );
            let key = h.finalize().into();
            expected.push(key);
            prev = Some(key);
        }
        assert_eq!(chain_keys(&d, &tokens), expected);
        assert_eq!(chain_keys_with_images(&d, &tokens, &future), expected);
    }

    #[test]
    fn image_starts_affect_exactly_the_checkpoints_and_blocks_covering_them() {
        let u = PREFIX_UNIT;
        let b = 3 * u;
        let d = Domain {
            block: b as u32,
            ..domain()
        };
        // Identical placeholders, including an image starting just before a block crossing.
        let tokens = vec![42; 3 * b + u + 7];
        let images = [
            image(u, 1),
            image(b - 1, 2),
            image(b, 3),
            image(3 * b + 1, 4),
            image(3 * b + u, 5),
        ];
        let chain = chain_keys_with_images(&d, &tokens, &images);
        assert_eq!(chain.len(), 3);
        for n in 0..=tokens.len() {
            assert_eq!(
                chain_keys_with_images(&d, &tokens[..n], &images),
                chain[..n / b]
            );
        }
        for (i, block) in tokens.chunks(b).enumerate() {
            let start = i * b;
            let prev = chain[..i].last().copied();
            let checkpoints = checkpoint_keys_with_images(&d, prev, start, block, &images);
            assert_eq!(checkpoints.len(), block.len() / u);
            if block.len() == b {
                assert_eq!(checkpoints.last(), Some(&chain[i]));
            }
            // Replay or extend a partial segment, with earlier images inherited only from prev.
            let remaining = &images[images.partition_point(|image| image.position < start)..];
            for n in 0..=block.len() {
                assert_eq!(
                    checkpoint_keys_with_images(&d, prev, start, &block[..n], remaining),
                    checkpoints[..n / u]
                );
            }
            for j in 0..images.len() {
                let mut changed = images;
                changed[j].digest[0] ^= 1;
                let other = chain_keys_with_images(&d, &tokens, &changed);
                let keys = checkpoint_keys_with_images(
                    &d,
                    other[..i].last().copied(),
                    start,
                    block,
                    &changed,
                );
                for (k, key) in keys.iter().enumerate() {
                    assert_eq!(
                        *key != checkpoints[k],
                        images[j].position < start + (k + 1) * u
                    );
                }
            }
        }
    }

    #[test]
    fn position_order_and_multiplicity_matter_even_within_one_unit() {
        let d = Domain {
            block: PREFIX_UNIT as u32,
            ..domain()
        };
        let tokens = vec![42; PREFIX_UNIT];
        let key = |images: &[ImageIdentity]| chain_keys_with_images(&d, &tokens, images)[0];
        let a = image(0, 1);
        let b = image(0, 2);
        assert_ne!(key(&[a]), key(&[]));
        assert_ne!(key(&[a]), key(&[image(1, 1)]));
        assert_ne!(key(&[a, b]), key(&[b, a]));
        assert_ne!(key(&[a, a]), key(&[a]));
    }

    #[test]
    #[should_panic(expected = "images must be in token order")]
    fn rejects_out_of_order_images() {
        chain_keys_with_images(&domain(), &[42; 4], &[image(4, 1), image(0, 2)]);
    }
    #[test]
    fn checkpoints_are_prefix_closed_and_end_at_the_full_block_key() {
        let d = Domain {
            block: 4 * PREFIX_UNIT as u32,
            ..domain()
        };
        let b = d.block as usize;
        let tokens: Vec<u32> = (0..2 * d.block).collect();
        let chain = chain_keys(&d, &tokens);
        for (block, prev, key) in [
            (&tokens[..b], None, chain[0]),
            (&tokens[b..], Some(chain[0]), chain[1]),
        ] {
            let checkpoints = checkpoint_keys(&d, prev, block);
            assert_eq!(checkpoints.len(), 4);
            assert_eq!(checkpoints[3], key);
            for len in 0..=b {
                assert_eq!(
                    checkpoint_keys(&d, prev, &block[..len]),
                    checkpoints[..len / PREFIX_UNIT]
                );
            }
            let mut diverged = block.to_vec();
            diverged[PREFIX_UNIT] ^= 1;
            let changed = checkpoint_keys(&d, prev, &diverged);
            assert_eq!(changed[0], checkpoints[0]);
            assert_ne!(changed[1], checkpoints[1]);
        }
        let other = Domain { rank: 1, ..d };
        assert_ne!(
            checkpoint_keys(&d, None, &tokens[..b]),
            checkpoint_keys(&other, None, &tokens[..b])
        );
        assert_ne!(
            checkpoint_keys(&d, Some(chain[0]), &tokens[b..]),
            checkpoint_keys(&d, Some(chain[1]), &tokens[b..])
        );
    }
    #[test]
    fn chain_is_stable_and_prefix_closed() {
        let d = domain();
        let ctx: Vec<u32> = (0..14).collect();
        let keys = chain_keys(&d, &ctx);
        assert_eq!(keys.len(), 3, "only full blocks");
        assert_eq!(keys, chain_keys(&d, &ctx), "stable");
        // Any prefix's chain is a prefix of the whole chain.
        for n in 0..ctx.len() {
            let k = chain_keys(&d, &ctx[..n]);
            assert_eq!(k.len(), n / 4);
            assert_eq!(k, keys[..n / 4]);
        }
        // A changed token changes its block's key and every later one, never an earlier one.
        let mut other = ctx.clone();
        other[5] = 99;
        let k2 = chain_keys(&d, &other);
        assert_eq!(k2[0], keys[0]);
        assert_ne!(k2[1], keys[1]);
        assert_ne!(k2[2], keys[2]);
        assert_eq!(
            keys.iter().collect::<std::collections::HashSet<_>>().len(),
            3,
            "distinct"
        );
    }

    #[test]
    fn every_domain_field_changes_the_keys() {
        let d = domain();
        let ctx: Vec<u32> = (0..8).collect();
        let base = chain_keys(&d, &ctx);
        let variants: [fn(&mut Domain); 6] = [
            |d| d.layout_sha[0] ^= 1,
            |d| d.config_sha[31] ^= 1,
            |d| d.build_id[7] ^= 1,
            |d| d.block = 2,
            |d| d.rank = 1,
            |d| d.size = 4,
        ];
        for (i, f) in variants.iter().enumerate() {
            let mut v = d.clone();
            f(&mut v);
            assert_ne!(v.sha(), d.sha(), "field {i}");
            assert_ne!(chain_keys(&v, &ctx)[0], base[0], "field {i}");
        }
    }

    #[test]
    fn dir_is_layout_then_rank() {
        let mut d = domain();
        d.rank = 1;
        let p = d.dir(Path::new("/r"));
        assert_eq!(p, Path::new("/r").join("01".repeat(32)).join("rank1"));
    }
}
