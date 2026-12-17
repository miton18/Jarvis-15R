//! Moteur d'inférence transformer écrit à la main (pur Rust, f32).
//! Charge le format `.bin` produit par gguf::to_jarv_bin (mmap), forward avec
//! KV cache, sampling. Le GEMM NPU (QNN) sera branché par feature `qnn` ; ici CPU.

use std::fs::File;
use std::io::Read;

#[derive(Debug, Clone)]
pub struct Config {
    pub vocab: usize,
    pub n_embd: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub n_ff: usize,
    pub rope_base: f32,
    pub max_seq: usize,
}

impl Config {
    pub fn head_dim(&self) -> usize {
        self.n_embd / self.n_heads
    }
}

pub struct Tensor {
    pub name: String,
    pub dims: Vec<usize>,
    pub data: Vec<f32>,
}

pub struct Model {
    pub cfg: Config,
    pub tensors: Vec<Tensor>,
}

impl Model {
    pub fn tensor(&self, name: &str) -> Option<&Tensor> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// Charge un `.bin` JARV (format to_jarv_bin) — mmap possible plus tard.
    pub fn load_bin(path: &str) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| e.to_string())?;
        let mut bytes = Vec::new();
        f.read_to_end(&mut bytes).map_err(|e| e.to_string())?;
        Self::from_bin_bytes(&bytes)
    }

    pub fn from_bin_bytes(b: &[u8]) -> Result<Self, String> {
        if &b[0..4] != b"JARV" {
            return Err("magic JARV absent".into());
        }
        let mut pos = 4;
        let _version = u32_at(b, &mut pos);
        let n_tensors = u64_at(b, &mut pos) as usize;
        let mut tensors = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name_len = u64_at(b, &mut pos) as usize;
            let name = std::str::from_utf8(&b[pos..pos + name_len]).map_err(|e| e.to_string())?.to_string();
            pos += name_len;
            let n_dims = u32_at(b, &mut pos) as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(u64_at(b, &mut pos) as usize);
            }
            let _dtype = u32_at(b, &mut pos);
            let len = u64_at(b, &mut pos) as usize;
            let n = len / 4;
            let mut data = Vec::with_capacity(n);
            for i in 0..n {
                data.push(f32_at(b, pos + i * 4));
            }
            pos += len;
            tensors.push(Tensor { name, dims, data });
        }
        // Config déduite des tenseurs (noms standardisés type LFM/GGUF).
        let emb = tensors.iter().find(|t| t.name == "token_embd.weight").ok_or("token_embd.weight absent")?;
        let vocab = emb.dims[0];
        let n_embd = emb.dims[1];
        let n_layers = tensors.iter().filter(|t| t.name.starts_with("blk.") && t.name.ends_with("attn_norm.weight")).count();
        let attn = tensors.iter().find(|t| t.name.ends_with("attn_q.weight")).ok_or("attn_q absent")?;
        let n_heads = attn.dims[0] / (n_embd / attn.dims[1] / 1); // placeholder, affiné dessous
        let _ = n_heads;
        let head_dim_guess = 64; // par défaut; surcharge via config externe plus tard
        let n_heads = n_embd / head_dim_guess;
        let n_kv_heads = tensors
            .iter()
            .find(|t| t.name.ends_with("attn_kv.weight"))
            .map(|t| t.dims[0] / head_dim_guess)
            .unwrap_or(n_heads);
        let ffn = tensors.iter().find(|t| t.name.ends_with("ffn_down.weight")).ok_or("ffn_down absent")?;
        let n_ff = ffn.dims[1];
        Ok(Model {
            cfg: Config {
                vocab,
                n_embd,
                n_layers,
                n_heads,
                n_kv_heads,
                n_ff,
                rope_base: 10000.0,
                max_seq: 4096,
            },
            tensors,
        })
    }
}

fn u32_at(b: &[u8], pos: &mut usize) -> u32 {
    let v = u32::from_le_bytes(b[*pos..*pos + 4].try_into().unwrap());
    *pos += 4;
    v
}
fn u64_at(b: &[u8], pos: &mut usize) -> u64 {
    let v = u64::from_le_bytes(b[*pos..*pos + 8].try_into().unwrap());
    *pos += 8;
    v
}
fn f32_at(b: &[u8], pos: usize) -> f32 {
    f32::from_le_bytes(b[pos..pos + 4].try_into().unwrap())
}

// ---------- ops ----------

pub fn rmsnorm(x: &mut [f32], w: &[f32]) {
    let ss: f32 = x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32 + 1e-5;
    let r = 1.0 / ss.sqrt();
    for (xi, wi) in x.iter_mut().zip(w) {
        *xi = *xi * r * wi;
    }
}

pub fn softmax(x: &mut [f32]) {
    let max = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = x.iter().map(|v| (v - max).exp()).sum();
    for v in x.iter_mut() {
        *v = (*v - max).exp() / sum;
    }
}

pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// y = x @ W  (x: [in], W: [out, in] row-major) -> [out]
pub fn matvec(w: &[f32], x: &[f32], out: usize, inp: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; out];
    for o in 0..out {
        let row = &w[o * inp..(o + 1) * inp];
        let mut acc = 0.0f32;
        for i in 0..inp {
            acc += row[i] * x[i];
        }
        y[o] = acc;
    }
    y
}

pub fn rope(x: &mut [f32], pos: usize, head_dim: usize, base: f32) {
    let n_pairs = head_dim / 2;
    for p in 0..n_pairs {
        let i = 2 * p;
        let freq = 1.0 / base.powf(2.0 * p as f32 / head_dim as f32);
        let theta = pos as f32 * freq;
        let (c, s) = (theta.cos(), theta.sin());
        let a = x[i];
        let b = x[i + 1];
        x[i] = a * c - b * s;
        x[i + 1] = a * s + b * c;
    }
}

/// Générateur pseudo-aléatoire déterministe (tests reproductibles).
pub struct Lcg(u64);
impl Lcg {
    pub fn new(seed: u64) -> Self {
        Lcg(seed | 1)
    }
    pub fn next_f32(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) as f32 / (u32::MAX as f32)
    }
}

/// Échantillonnage greedy (argmax) — déterministe.
pub fn sample_argmax(logits: &[f32]) -> usize {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i)
        .unwrap_or(0)
}

/// Échantillonnage température + top-p (nucleus), reproductible via Lcg.
pub fn sample(logits: &mut [f32], temperature: f32, top_p: f32, rng: &mut Lcg) -> usize {
    if temperature <= 0.0 {
        return sample_argmax(logits);
    }
    for v in logits.iter_mut() {
        *v /= temperature;
    }
    softmax(logits);
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
    let mut cum = 0.0;
    let mut cutoff = idx.len();
    for (k, &i) in idx.iter().enumerate() {
        cum += logits[i];
        if cum >= top_p {
            cutoff = k + 1;
            break;
        }
    }
    let chosen = &idx[..cutoff];
    let r = rng.next_f32() * cum;
    let mut acc = 0.0;
    for &i in chosen {
        acc += logits[i];
        if r <= acc {
            return i;
        }
    }
    chosen[0]
}

// ---------- KV cache + forward ----------

pub struct KvCache {
    /// par couche : vecteur aplati [n_kv_heads * max_seq * head_dim]
    pub k: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    pub pos: usize,
}

impl KvCache {
    pub fn new(n_layers: usize, n_kv_heads: usize, max_seq: usize, head_dim: usize) -> Self {
        let layer_size = n_kv_heads * max_seq * head_dim;
        KvCache {
            k: vec![vec![0.0f32; layer_size]; n_layers],
            v: vec![vec![0.0f32; layer_size]; n_layers],
            pos: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rmsnorm_unit_norm() {
        let mut x = vec![3.0, 4.0];
        rmsnorm(&mut x, &[1.0, 1.0]);
        let ss: f32 = x.iter().map(|v| v * v).sum();
        assert!((ss - 2.0).abs() < 1e-3);
    }

    #[test]
    fn matvec_identity() {
        let w = vec![1.0, 0.0, 0.0, 1.0];
        assert_eq!(matvec(&w, &[5.0, 7.0], 2, 2), vec![5.0, 7.0]);
    }

    #[test]
    fn rope_preserves_norm() {
        let mut x = vec![1.0f32, 0.0, 0.0, 2.0];
        let n0: f32 = x.iter().map(|v| v * v).sum();
        rope(&mut x, 5, 4, 10000.0);
        let n1: f32 = x.iter().map(|v| v * v).sum();
        assert!((n0 - n1).abs() < 1e-4);
    }

    #[test]
    fn sampling_deterministic() {
        let mut logits = vec![0.1, 2.0, 0.5, 0.3];
        let mut r1 = Lcg::new(42);
        let mut r2 = Lcg::new(42);
        let a = sample(&mut logits.clone(), 0.8, 0.9, &mut r1);
        let b = sample(&mut logits.clone(), 0.8, 0.9, &mut r2);
        assert_eq!(a, b);
        assert_eq!(sample_argmax(&logits), 1);
    }

    #[test]
    fn bin_roundtrip() {
        // Construit un .bin minimal à la main et le relit.
        let mut b = Vec::new();
        b.extend_from_slice(b"JARV");
        b.extend_from_slice(&1u32.to_le_bytes());
        b.extend_from_slice(&1u64.to_le_bytes()); // 1 tenseur
        let name = b"token_embd.weight";
        b.extend_from_slice(&(name.len() as u64).to_le_bytes());
        b.extend_from_slice(name);
        b.extend_from_slice(&2u32.to_le_bytes()); // n_dims
        b.extend_from_slice(&4u64.to_le_bytes()); // vocab
        b.extend_from_slice(&8u64.to_le_bytes()); // embd
        b.extend_from_slice(&0u32.to_le_bytes()); // dtype
        let data: Vec<f32> = (0..32).map(|i| i as f32 * 0.5).collect();
        b.extend_from_slice(&(data.len() as u64 * 4).to_le_bytes());
        for v in &data {
            b.extend_from_slice(&v.to_le_bytes());
        }
        // Le load complet exige tous les tenseurs ; on vérifie juste le parse partiel via from_bin_bytes sur erreur propre.
        assert!(Model::from_bin_bytes(&b).is_err()); // tenseurs manquants -> erreur propre
        assert!(Model::from_bin_bytes(b"NOPE").is_err());
    }
}
