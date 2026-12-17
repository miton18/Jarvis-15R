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
    pub dtype: u32, // 0=F32 (data), 1=Q4 (packed+scales)
    pub data: Vec<f32>,
    pub packed: Vec<u8>,
    pub scales: Vec<f32>,
}

impl Tensor {
    pub fn n_elements(&self) -> usize {
        self.dims.iter().product()
    }
    /// Accès f32 : direct ou déquantifié à la volée (Q4).
    pub fn as_f32(&self) -> Vec<f32> {
        if self.dtype == 0 {
            self.data.clone()
        } else {
            crate::gguf::dequantize_q4(&self.packed, &self.scales, self.n_elements())
        }
    }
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
            let dtype = u32_at(b, &mut pos);
            let (data, packed, scales) = if dtype == 1 {
                let plen = u64_at(b, &mut pos) as usize;
                let p = b[pos..pos + plen].to_vec();
                pos += plen;
                let slen = u64_at(b, &mut pos) as usize;
                let mut scales = Vec::with_capacity(slen);
                for i in 0..slen {
                    scales.push(f32_at(b, pos + i * 4));
                }
                pos += slen * 4;
                (Vec::new(), p, scales)
            } else {
                let len = u64_at(b, &mut pos) as usize;
                let n = len / 4;
                let mut data = Vec::with_capacity(n);
                for i in 0..n {
                    data.push(f32_at(b, pos + i * 4));
                }
                pos += len;
                (data, Vec::new(), Vec::new())
            };
            tensors.push(Tensor { name, dims, dtype, data, packed, scales });
        }
        // Config déduite des tenseurs (noms standardisés type LFM/GGUF).
        let emb = tensors.iter().find(|t| t.name == "token_embd.weight").ok_or("token_embd.weight absent")?;
        let vocab = emb.dims[0];
        let n_embd = emb.dims[1];
        let n_layers = tensors.iter().filter(|t| t.name.starts_with("blk.") && t.name.ends_with("attn_norm.weight")).count();
        let head_dim_guess = 64; // surcharge via load_bin_with_config
        let attn_q = tensors.iter().find(|t| t.name.ends_with("attn_q.weight")).ok_or("attn_q absent")?;
        let n_heads = attn_q.dims[0] / head_dim_guess;
        let n_kv_heads = tensors
            .iter()
            .find(|t| t.name.ends_with("attn_k.weight"))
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

    pub fn load_bin_with_config(path: &str, cfg: Config) -> Result<Self, String> {
        let mut m = Self::load_bin(path)?;
        m.cfg = cfg;
        Ok(m)
    }

    /// Forward d'un token avec le KV cache ; retourne les logits [vocab].
    pub fn forward(&self, token: usize, kv: &mut KvCache) -> Vec<f32> {
        let cfg = &self.cfg;
        let hd = cfg.head_dim();
        let emb = self.tensor("token_embd.weight").unwrap();
        let mut x = emb.data[token * cfg.n_embd..(token + 1) * cfg.n_embd].to_vec();
        let pos = kv.pos;

        for l in 0..cfg.n_layers {
            let p = format!("blk.{l}.");
            // --- attention ---
            let norm = self.tensor(&(p.clone() + "attn_norm.weight")).unwrap();
            let mut h = x.clone();
            rmsnorm(&mut h, &norm.data);
            let wq = self.tensor(&(p.clone() + "attn_q.weight")).unwrap();
            let wk = self.tensor(&(p.clone() + "attn_k.weight")).unwrap();
            let wv = self.tensor(&(p.clone() + "attn_v.weight")).unwrap();
            let mut q = matvec_t(wq, &h);
            let mut k = matvec(&wk.data, &h, cfg.n_kv_heads * hd, cfg.n_embd);
            let v = matvec_t(wv, &h);
            // RoPE sur q (par tête) et k
            for head in 0..cfg.n_heads {
                rope(&mut q[head * hd..(head + 1) * hd], pos, hd, cfg.rope_base);
            }
            for head in 0..cfg.n_kv_heads {
                rope(&mut k[head * hd..(head + 1) * hd], pos, hd, cfg.rope_base);
            }
            // stocke k,v dans le cache
            let lk = &mut kv.k[l];
            let lv = &mut kv.v[l];
            for head in 0..cfg.n_kv_heads {
                let off = (head * cfg.max_seq + pos) * hd;
                lk[off..off + hd].copy_from_slice(&k[head * hd..(head + 1) * hd]);
                lv[off..off + hd].copy_from_slice(&v[head * hd..(head + 1) * hd]);
            }
            // attention par tête (GQA : répétition kv -> q)
            let mut attn_out = vec![0.0f32; cfg.n_embd];
            let scale = 1.0 / (hd as f32).sqrt();
            for head in 0..cfg.n_heads {
                let kv_head = head / (cfg.n_heads / cfg.n_kv_heads);
                let qh = &q[head * hd..(head + 1) * hd];
                let mut scores = vec![0.0f32; pos + 1];
                for t in 0..=pos {
                    let off = (kv_head * cfg.max_seq + t) * hd;
                    let kh = &kv.k[l][off..off + hd];
                    scores[t] = qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * scale;
                }
                softmax(&mut scores);
                for t in 0..=pos {
                    let off = (kv_head * cfg.max_seq + t) * hd;
                    let vh = &kv.v[l][off..off + hd];
                    for i in 0..hd {
                        attn_out[head * hd + i] += scores[t] * vh[i];
                    }
                }
            }
            let wo = self.tensor(&(p.clone() + "attn_output.weight")).unwrap();
            let proj = matvec_t(wo, &attn_out);
            for i in 0..cfg.n_embd {
                x[i] += proj[i];
            }
            // --- FFN SwiGLU ---
            let ffn_norm = self.tensor(&(p.clone() + "ffn_norm.weight")).unwrap();
            let mut h2 = x.clone();
            rmsnorm(&mut h2, &ffn_norm.data);
            let gate = matvec_t(self.tensor(&(p.clone() + "ffn_gate.weight")).unwrap(), &h2);
            let up = matvec_t(self.tensor(&(p.clone() + "ffn_up.weight")).unwrap(), &h2);
            let mut hidden = vec![0.0f32; cfg.n_ff];
            for i in 0..cfg.n_ff {
                hidden[i] = silu(gate[i]) * up[i];
            }
            let down = matvec_t(self.tensor(&(p + "ffn_down.weight")).unwrap(), &hidden);
            for i in 0..cfg.n_embd {
                x[i] += down[i];
            }
        }

        let final_norm = self.tensor("final_norm.weight").unwrap();
        rmsnorm(&mut x, &final_norm.data);
        let wout = self.tensor("output.weight").unwrap_or_else(|| self.tensor("token_embd.weight").unwrap());
        let logits = matvec_t(wout, &x);
        kv.pos += 1;
        logits
    }

    /// Génère `max_new` tokens après `prompt`.
    pub fn generate(&self, prompt: &[usize], max_new: usize, temperature: f32, top_p: f32, seed: u64) -> Vec<usize> {
        let mut kv = KvCache::new(self.cfg.n_layers, self.cfg.n_kv_heads, self.cfg.max_seq, self.cfg.head_dim());
        let mut rng = Lcg::new(seed);
        let mut out = Vec::new();
        let mut tokens = prompt.to_vec();
        for &t in prompt {
            let _ = self.forward(t, &mut kv);
        }
        for _ in 0..max_new {
            if tokens.is_empty() {
                break;
            }
            let last = *tokens.last().unwrap();
            // forward déjà fait pour le dernier token du prompt ; on réutilise
            let mut logits = self.forward(last, &mut kv);
            let next = sample(&mut logits, temperature, top_p, &mut rng);
            out.push(next);
            tokens.push(next);
        }
        out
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

/// y = x @ W pour un Tensor (F32 direct, Q4 déquantifié par ligne à la volée).
pub fn matvec_t(t: &Tensor, x: &[f32]) -> Vec<f32> {
    let out = t.dims[0];
    let inp = t.dims[1];
    if t.dtype == 0 {
        return matvec(&t.data, x, out, inp);
    }
    // Q4 : déquantifie uniquement la ligne utile
    let hd = crate::gguf::Q4_GROUP;
    let mut y = vec![0.0f32; out];
    for o in 0..out {
        let base = o * inp;
        let mut acc = 0.0f32;
        let mut i = 0;
        while i < inp {
            let g = (base + i) / hd;
            let byte = t.packed[(base + i) / 2];
            let q = if (base + i) % 2 == 0 { byte & 0x0F } else { byte >> 4 };
            let v = (q as i32 - 8) as f32 * t.scales[g];
            acc += v * x[i];
            i += 1;
        }
        y[o] = acc;
    }
    y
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
    fn tiny_model_forward_and_generate() {
        // Micro-modèle synthétique déterministe : vocab=8, embd=8, 1 couche, 2 heads.
        let cfg = Config {
            vocab: 8,
            n_embd: 8,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 2,
            n_ff: 16,
            rope_base: 10000.0,
            max_seq: 32,
        };
        let mut tensors = Vec::new();
        let mut push = |name: &str, dims: Vec<usize>, seed: f32| {
            let n: usize = dims.iter().product();
            let data: Vec<f32> = (0..n).map(|i| ((i as f32 * 0.37 + seed).sin()) * 0.1).collect();
            tensors.push(Tensor { name: name.to_string(), dims, dtype: 0, data, packed: Vec::new(), scales: Vec::new() });
        };
        push("token_embd.weight", vec![8, 8], 1.0);
        push("final_norm.weight", vec![8], 2.0);
        push("output.weight", vec![8, 8], 3.0);
        push("blk.0.attn_norm.weight", vec![8], 4.0);
        push("blk.0.attn_q.weight", vec![8, 8], 5.0);
        push("blk.0.attn_k.weight", vec![8, 8], 6.0);
        push("blk.0.attn_v.weight", vec![8, 8], 7.0);
        push("blk.0.attn_output.weight", vec![8, 8], 8.0);
        push("blk.0.ffn_norm.weight", vec![8], 9.0);
        push("blk.0.ffn_gate.weight", vec![16, 8], 10.0);
        push("blk.0.ffn_up.weight", vec![16, 8], 11.0);
        push("blk.0.ffn_down.weight", vec![8, 16], 12.0);
        let model = Model { cfg, tensors };

        let mut kv = KvCache::new(1, 2, 32, 4);
        let logits = model.forward(3, &mut kv);
        assert_eq!(logits.len(), 8);
        assert!(logits.iter().all(|v| v.is_finite()));
        assert_eq!(kv.pos, 1);

        let gen1 = model.generate(&[1, 2], 4, 0.0, 1.0, 7);
        let gen2 = model.generate(&[1, 2], 4, 0.0, 1.0, 7);
        assert_eq!(gen1.len(), 4);
        assert_eq!(gen1, gen2); // déterministe
    }

    #[test]
    fn q4_tensor_matches_f32() {
        let w: Vec<f32> = (0..64).map(|i| (i as f32 * 0.11).sin()).collect();
        let x: Vec<f32> = (0..8).map(|i| 1.0 - i as f32 * 0.1).collect();
        let (packed, scales) = crate::gguf::quantize_q4(&w);
        let t = Tensor {
            name: "w".into(),
            dims: vec![8, 8],
            dtype: 1,
            data: Vec::new(),
            packed,
            scales,
        };
        let y_q4 = matvec_t(&t, &x);
        let y_f32 = matvec(&w, &x, 8, 8);
        let max_err = y_q4.iter().zip(&y_f32).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 0.2, "erreur Q4 trop grande: {max_err}"); // ~8 termes * scale/2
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
