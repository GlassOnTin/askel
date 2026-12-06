//! Pure `no_std`-friendly SHA-256 implementation for content-addressed KV/SSM slabs
//! and ledger/checkpoint digests.

pub type Sha256Digest = [u8; 32];

const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

const H0: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

pub struct Sha256 {
    h: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Sha256 {
    pub const fn new() -> Self {
        Self {
            h: H0,
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            if data.len() < need {
                self.buf[self.buf_len..self.buf_len + data.len()].copy_from_slice(data);
                self.buf_len += data.len();
                return;
            }
            self.buf[self.buf_len..64].copy_from_slice(&data[..need]);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
            data = &data[need..];
        }
        let n_blocks = data.len() / 64;
        if n_blocks > 0 {
            let full_bytes = n_blocks * 64;
            self.compress_blocks(&data[..full_bytes]);
            data = &data[full_bytes..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> Sha256Digest {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            for b in &mut self.buf[self.buf_len..64] {
                *b = 0;
            }
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        for b in &mut self.buf[self.buf_len..56] {
            *b = 0;
        }
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = [0u8; 32];
        for (i, word) in self.h.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    #[inline]
    fn compress(&mut self, block: &[u8; 64]) {
        self.compress_blocks(block);
    }

    #[inline]
    fn compress_blocks(&mut self, blocks: &[u8]) {
        #[cfg(target_arch = "x86_64")]
        {
            if has_x86_shani() {
                unsafe { compress_blocks_x86_shani(&mut self.h, blocks) };
                return;
            }
        }
        for chunk in blocks.chunks_exact(64) {
            let blk: &[u8; 64] = chunk.try_into().unwrap();
            Self::compress_scalar(&mut self.h, blk);
        }
    }

    pub fn compress_scalar(state: &mut [u32; 8], block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_x86_shani() -> bool {
    use std::sync::atomic::{AtomicU8, Ordering};
    static CACHED: AtomicU8 = AtomicU8::new(0);
    let v = CACHED.load(Ordering::Relaxed);
    if v != 0 {
        return v == 2;
    }
    let ok = std::arch::is_x86_feature_detected!("sha")
        && std::arch::is_x86_feature_detected!("sse4.1")
        && std::arch::is_x86_feature_detected!("ssse3");
    CACHED.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
    ok
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sha", enable = "sse4.1", enable = "ssse3")]
unsafe fn compress_blocks_x86_shani(state: &mut [u32; 8], blocks: &[u8]) {
    use core::arch::x86_64::*;

    let bswap = _mm_set_epi8(12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3);

    let tmp0 = unsafe { _mm_loadu_si128(state.as_ptr() as *const __m128i) };
    let tmp1 = unsafe { _mm_loadu_si128(state.as_ptr().add(4) as *const __m128i) };
    let badc = _mm_shuffle_epi32(tmp0, 0xB1);
    let hgfe = _mm_shuffle_epi32(tmp1, 0x1B);
    let mut abef = _mm_alignr_epi8(badc, hgfe, 8);
    let mut cdgh = _mm_blend_epi16(hgfe, badc, 0xF0);

    macro_rules! rnd4 {
        ($abef:ident, $cdgh:ident, $msg:ident, $ki:expr) => {{
            let kv = unsafe { _mm_loadu_si128(K.as_ptr().add($ki) as *const __m128i) };
            let wk = _mm_add_epi32($msg, kv);
            $cdgh = _mm_sha256rnds2_epu32($cdgh, $abef, wk);
            let wk_hi = _mm_shuffle_epi32(wk, 0x0E);
            $abef = _mm_sha256rnds2_epu32($abef, $cdgh, wk_hi);
        }};
    }

    macro_rules! sched {
        ($m0:ident, $m1:ident, $m2:ident, $m3:ident) => {{
            let t = _mm_alignr_epi8($m3, $m2, 4);
            $m0 = _mm_add_epi32(_mm_sha256msg1_epu32($m0, $m1), t);
            $m0 = _mm_sha256msg2_epu32($m0, $m3);
        }};
    }

    for chunk in blocks.chunks_exact(64) {
        let abef_save = abef;
        let cdgh_save = cdgh;
        let p = chunk.as_ptr();

        let mut m0 = _mm_shuffle_epi8(unsafe { _mm_loadu_si128(p as *const __m128i) }, bswap);
        let mut m1 =
            _mm_shuffle_epi8(unsafe { _mm_loadu_si128(p.add(16) as *const __m128i) }, bswap);
        let mut m2 =
            _mm_shuffle_epi8(unsafe { _mm_loadu_si128(p.add(32) as *const __m128i) }, bswap);
        let mut m3 =
            _mm_shuffle_epi8(unsafe { _mm_loadu_si128(p.add(48) as *const __m128i) }, bswap);

        rnd4!(abef, cdgh, m0, 0);
        rnd4!(abef, cdgh, m1, 4);
        rnd4!(abef, cdgh, m2, 8);
        rnd4!(abef, cdgh, m3, 12);

        sched!(m0, m1, m2, m3);
        rnd4!(abef, cdgh, m0, 16);
        sched!(m1, m2, m3, m0);
        rnd4!(abef, cdgh, m1, 20);
        sched!(m2, m3, m0, m1);
        rnd4!(abef, cdgh, m2, 24);
        sched!(m3, m0, m1, m2);
        rnd4!(abef, cdgh, m3, 28);

        sched!(m0, m1, m2, m3);
        rnd4!(abef, cdgh, m0, 32);
        sched!(m1, m2, m3, m0);
        rnd4!(abef, cdgh, m1, 36);
        sched!(m2, m3, m0, m1);
        rnd4!(abef, cdgh, m2, 40);
        sched!(m3, m0, m1, m2);
        rnd4!(abef, cdgh, m3, 44);

        sched!(m0, m1, m2, m3);
        rnd4!(abef, cdgh, m0, 48);
        sched!(m1, m2, m3, m0);
        rnd4!(abef, cdgh, m1, 52);
        sched!(m2, m3, m0, m1);
        rnd4!(abef, cdgh, m2, 56);
        sched!(m3, m0, m1, m2);
        rnd4!(abef, cdgh, m3, 60);

        abef = _mm_add_epi32(abef, abef_save);
        cdgh = _mm_add_epi32(cdgh, cdgh_save);
    }

    let t0 = _mm_shuffle_epi32(abef, 0x1B);
    let t1 = _mm_shuffle_epi32(cdgh, 0xB1);
    let abcd = _mm_blend_epi16(t0, t1, 0xF0);
    let efgh = _mm_alignr_epi8(t1, t0, 8);
    unsafe {
        _mm_storeu_si128(state.as_mut_ptr() as *mut __m128i, abcd);
        _mm_storeu_si128(state.as_mut_ptr().add(4) as *mut __m128i, efgh);
    }
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

pub fn sha256_bytes(data: &[u8]) -> Sha256Digest {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

pub fn digest_to_hex(d: &Sha256Digest) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in d {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xF) as usize] as char);
    }
    out
}

pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_nist_vectors_and_scalar_parity() {
        assert_eq!(
            digest_to_hex(&sha256_bytes(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            digest_to_hex(&sha256_bytes(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        let payload: Vec<u8> = (0..32_776usize)
            .map(|i| ((i.wrapping_mul(131) ^ (i >> 5)) & 0xFF) as u8)
            .collect();
        let fast = sha256_bytes(&payload);
        let mut h_sc = H0;
        for blk in payload[..(payload.len() / 64) * 64].chunks_exact(64) {
            Sha256::compress_scalar(&mut h_sc, blk.try_into().unwrap());
        }
        let mut h_hw = H0;
        #[cfg(target_arch = "x86_64")]
        if has_x86_shani() {
            unsafe { compress_blocks_x86_shani(&mut h_hw, &payload[..(payload.len() / 64) * 64]) };
            assert_eq!(h_hw, h_sc, "SHA-NI vs scalar state mismatch");
        }
        let _ = h_hw;
        let mut streamed = Sha256::new();
        for ch in payload.chunks(137) {
            streamed.update(ch);
        }
        assert_eq!(fast, streamed.finalize());
    }
}
