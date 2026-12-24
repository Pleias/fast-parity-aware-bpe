//! A small, fast, non-cryptographic hasher for integer keys (the FxHash scheme: rotate, xor, multiply).

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// The multiplier of FxHash.
pub(crate) const K: u64 = 0x517c_c1b7_2722_0a95;

/// FxHash-style hasher. The hash only decides how pairs and words are spread over shards and maps; the merges do not
/// depend on it.
#[derive(Default)]
pub(crate) struct Fx(u64);

impl Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, b: &[u8]) {
        let mut c = b.chunks_exact(8);
        for x in &mut c {
            self.write_u64(u64::from_le_bytes(x.try_into().expect("8 bytes")));
        }
        let r = c.remainder();
        if !r.is_empty() {
            let mut t = [0u8; 8];
            t[..r.len()].copy_from_slice(r);
            self.write_u64(u64::from_le_bytes(t) ^ ((r.len() as u64) << 59));
        }
    }
    fn write_u32(&mut self, x: u32) {
        self.write_u64(x as u64)
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(K);
    }
    fn write_usize(&mut self, x: usize) {
        self.write_u64(x as u64)
    }
}

pub(crate) type FxMap<A, B> = HashMap<A, B, BuildHasherDefault<Fx>>;
