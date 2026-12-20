//! Deterministic 32-bit Mersenne Twister (`MT19937`) PRNG matching NumPy's `RandomState`.
//!
//! Ensures bit-identical autoencoder weight initialization with the reference
//! `Kitsune-py` / `KitNET` implementation when seeded with `1234`.

/// Bit-exact 32-bit Mersenne Twister (`MT19937`) matching `numpy.random.RandomState`.
///
/// Using the exact same PRNG and double-conversion formula (`rk_double`) as NumPy ensures
/// deterministic, bit-identical weight initialization with the reference `Kitsune-py` / `KitNET`
/// implementation when seeded with `1234`.
#[derive(Debug, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Mt19937 {
    #[cfg_attr(feature = "serde", serde(with = "array_serde"))]
    key: [u32; 624],
    pos: usize,
}

const N: usize = 624;
const M: usize = 397;
const MATRIX_A: u32 = 0x9908_b0df;
const UPPER_MASK: u32 = 0x8000_0000;
const LOWER_MASK: u32 = 0x7fff_ffff;

impl Default for Mt19937 {
    fn default() -> Self {
        Self::new(1234)
    }
}

impl Mt19937 {
    /// Creates a new `MT19937` generator initialized with `seed` (matches `np.random.RandomState(seed)`).
    pub fn new(seed: u32) -> Self {
        let mut key = [0u32; N];
        key[0] = seed;
        for pos in 1..N {
            let prev = key[pos - 1];
            key[pos] = 1_812_433_253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(pos as u32);
        }
        Self { key, pos: N }
    }

    #[inline]
    fn twist(&mut self) {
        for i in 0..(N - M) {
            let y = (self.key[i] & UPPER_MASK) | (self.key[i + 1] & LOWER_MASK);
            self.key[i] = self.key[i + M] ^ (y >> 1) ^ ((y & 1).wrapping_neg() & MATRIX_A);
        }
        for i in (N - M)..(N - 1) {
            let y = (self.key[i] & UPPER_MASK) | (self.key[i + 1] & LOWER_MASK);
            self.key[i] = self.key[i - (N - M)] ^ (y >> 1) ^ ((y & 1).wrapping_neg() & MATRIX_A);
        }
        let y = (self.key[N - 1] & UPPER_MASK) | (self.key[0] & LOWER_MASK);
        self.key[N - 1] = self.key[M - 1] ^ (y >> 1) ^ ((y & 1).wrapping_neg() & MATRIX_A);
        self.pos = 0;
    }

    /// Generates the next 32-bit unsigned integer (`rk_random`).
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        if self.pos >= N {
            self.twist();
        }
        let mut y = self.key[self.pos];
        self.pos += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    /// Generates a 53-bit precision float in `[0.0, 1.0)` matching NumPy's `rk_double`.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        let a = (self.next_u32() >> 5) as f64;
        let b = (self.next_u32() >> 6) as f64;
        (a * 67_108_864.0 + b) / 9_007_199_254_740_992.0
    }

    /// Samples uniformly from `[low, high)` matching `RandomState.uniform(low, high)`.
    #[inline]
    pub fn uniform(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.next_f64()
    }

    /// Samples a Bernoulli(p) trial (`0.0` or `1.0`) matching `RandomState.binomial(n=1, p=p)`.
    #[inline]
    pub fn bernoulli(&mut self, p: f64) -> f64 {
        let p = p.clamp(0.0, 1.0);
        let u = self.next_f64();
        if p <= 0.5 {
            let qn = (1.0 - p).ln().exp();
            if u > qn {
                1.0
            } else {
                0.0
            }
        } else {
            let q = 1.0 - p;
            let qn = (1.0 - q).ln().exp();
            if u > qn {
                0.0
            } else {
                1.0
            }
        }
    }
}

#[cfg(feature = "serde")]
mod array_serde {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S>(arr: &[u32; 624], serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        arr.as_slice().serialize(serializer)
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<[u32; 624], D::Error>
    where
        D: Deserializer<'de>,
    {
        let v = Vec::<u32>::deserialize(deserializer)?;
        v.try_into()
            .map_err(|_| serde::de::Error::custom("expected 624 u32 elements for MT19937 state"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_numpy_random_state_1234() {
        let mut rng = Mt19937::new(1234);
        let expected = [
            0.1915194503788923,
            0.6221087710398319,
            0.4377277390071145,
            0.7853585837137692,
            0.7799758081188035,
        ];
        for exp in expected {
            let got = rng.uniform(0.0, 1.0);
            assert!(
                (got - exp).abs() < 1e-16,
                "got {got:.17} != expected {exp:.17}"
            );
        }
    }

    #[test]
    fn matches_numpy_random_state_1234_binomial_n1() {
        let cases: &[(f64, [f64; 12])] = &[
            (
                0.2,
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0],
            ),
            (
                0.5,
                [0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0],
            ),
            (
                0.7,
                [1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0],
            ),
            (
                0.9,
                [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0],
            ),
        ];
        for &(p, expected) in cases {
            let mut rng = Mt19937::new(1234);
            let got: Vec<f64> = (0..12).map(|_| rng.bernoulli(p)).collect();
            assert_eq!(got, expected, "mismatch for p={p}");
        }
    }
}
