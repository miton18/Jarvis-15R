//! Pipeline audio pur Rust : buffer circulaire, VAD par énergie, frames 16 kHz.

pub const SAMPLE_RATE: u32 = 16_000;
pub const FRAME_MS: usize = 30; // frame de 30 ms = 480 échantillons
pub const FRAME_SAMPLES: usize = (SAMPLE_RATE as usize / 1000) * FRAME_MS;

/// Anneau de samples PCM16 mono 16 kHz.
pub struct RingBuffer {
    buf: Vec<i16>,
    pos: usize,
}

impl RingBuffer {
    pub fn new(capacity: usize) -> Self {
        RingBuffer {
            buf: vec![0; capacity],
            pos: 0,
        }
    }

    pub fn push(&mut self, samples: &[i16]) {
        for &s in samples {
            self.buf[self.pos] = s;
            self.pos = (self.pos + 1) % self.buf.len();
        }
    }

    /// Copie les `n` derniers échantillons (ordre chronologique).
    pub fn last(&self, n: usize) -> Vec<i16> {
        let cap = self.buf.len();
        let n = n.min(cap);
        let start = (self.pos + cap - n) % cap;
        (0..n)
            .map(|i| self.buf[(start + i) % cap])
            .collect()
    }
}

/// VAD simple par énergie RMS, avec hystérésis.
pub struct EnergyVad {
    pub threshold_on: f32,
    pub threshold_off: f32,
    pub active: bool,
}

impl EnergyVad {
    pub fn new(threshold_on: f32, threshold_off: f32) -> Self {
        EnergyVad {
            threshold_on,
            threshold_off,
            active: false,
        }
    }

    pub fn process(&mut self, frame: &[i16]) -> bool {
        let rms = rms(frame);
        if self.active {
            if rms < self.threshold_off {
                self.active = false;
            }
        } else if rms > self.threshold_on {
            self.active = true;
        }
        self.active
    }
}

pub fn rms(frame: &[i16]) -> f32 {
    if frame.is_empty() {
        return 0.0;
    }
    let sum: f64 = frame.iter().map(|&s| (s as f64) * (s as f64)).sum();
    (sum / frame.len() as f64).sqrt() as f32
}

/// Découpe un bloc PCM en frames de FRAME_SAMPLES (dernier frame complété seulement).
pub fn frames_of(block: &[i16]) -> Vec<&[i16]> {
    block.chunks_exact(FRAME_SAMPLES).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_buffer_keeps_last_n_in_order() {
        let mut rb = RingBuffer::new(8);
        rb.push(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10]);
        assert_eq!(rb.last(4), vec![7, 8, 9, 10]);
    }

    #[test]
    fn vad_hysteresis() {
        let mut vad = EnergyVad::new(1000.0, 200.0);
        let loud = vec![5000i16; FRAME_SAMPLES];
        let quiet = vec![0i16; FRAME_SAMPLES];
        assert!(vad.process(&loud));
        assert!(vad.process(&loud));
        let mid = vec![300i16; FRAME_SAMPLES];
        assert!(vad.process(&mid)); // entre off et on : reste actif
        assert!(!vad.process(&quiet));
    }

    #[test]
    fn rms_values() {
        assert_eq!(rms(&[]), 0.0);
        let f = vec![1000i16; 100];
        assert!((rms(&f) - 1000.0).abs() < 0.01);
    }

    #[test]
    fn frames_split() {
        let block = vec![0i16; FRAME_SAMPLES * 2 + 10];
        assert_eq!(frames_of(&block).len(), 2);
    }
}
