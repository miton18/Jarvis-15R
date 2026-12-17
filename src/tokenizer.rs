//! Tokenizer BPE minimal : parse tokenizer.json (vocab + merges), encode/décode.
//! Pur serde_json, aucune lib externe.

use serde_json::Value;
use std::collections::HashMap;

pub struct Tokenizer {
    pub vocab: HashMap<String, u32>,
    pub merges: Vec<(String, String)>,
    ranks: HashMap<(String, String), usize>,
    pub inv_vocab: Vec<String>,
}

impl Tokenizer {
    pub fn from_json_str(s: &str) -> Result<Self, String> {
        let v: Value = serde_json::from_str(s).map_err(|e| e.to_string())?;
        let model = &v["model"];
        let vocab = model["vocab"].as_object().ok_or("vocab absent")?;
        let mut vocab_map = HashMap::new();
        let mut inv_vocab: Vec<String> = vec![String::new(); vocab.len()];
        for (tok, id) in vocab {
            let id = id.as_u64().ok_or("id non entier")? as u32;
            inv_vocab[id as usize] = tok.clone();
            vocab_map.insert(tok.clone(), id);
        }
        let merges: Vec<(String, String)> = model["merges"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|m| {
                        let s = m.as_str()?;
                        let mut it = s.splitn(2, ' ');
                        Some((it.next()?.to_string(), it.next()?.to_string()))
                    })
                    .collect()
            })
            .unwrap_or_default();
        let ranks = merges
            .iter()
            .enumerate()
            .map(|(i, m)| (m.clone(), i))
            .collect();
        Ok(Tokenizer {
            vocab: vocab_map,
            merges,
            ranks,
            inv_vocab,
        })
    }

    /// Encode : BPE greedy avec rangs de merges.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        // pré-tokenisation : espaces gardés comme "Ġ"
        let mut words: Vec<String> = Vec::new();
        let mut cur = String::new();
        for ch in text.chars() {
            if ch == ' ' {
                if !cur.is_empty() {
                    words.push(cur.clone());
                    cur.clear();
                }
                words.push("Ġ".to_string());
            } else {
                cur.push(ch);
            }
        }
        if !cur.is_empty() {
            words.push(cur);
        }
        let mut out = Vec::new();
        for w in words {
            let mut parts: Vec<String> = w.chars().map(|c| c.to_string()).collect();
            loop {
                let mut best: Option<(usize, usize)> = None;
                for i in 0..parts.len().saturating_sub(1) {
                    if let Some(&r) = self.ranks.get(&(parts[i].clone(), parts[i + 1].clone())) {
                        if best.map(|(_, br)| r < br).unwrap_or(true) {
                            best = Some((i, r));
                        }
                    }
                }
                match best {
                    Some((i, _)) => {
                        let merged = format!("{}{}", parts[i], parts[i + 1]);
                        parts.splice(i..=i + 1, [merged]);
                    }
                    None => break,
                }
            }
            for p in parts {
                if let Some(&id) = self.vocab.get(&p) {
                    out.push(id);
                }
            }
        }
        out
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut s = String::new();
        for &id in ids {
            if let Some(tok) = self.inv_vocab.get(id as usize) {
                s.push_str(&tok.replace('Ġ', " "));
            }
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_tokenizer() -> Tokenizer {
        // vocab minimal : caractères + merges "l"+"o" -> "lo", "lo"+"w" -> "low"
        let json = r#"{
            "model": {
                "type": "BPE",
                "vocab": {"l":0, "o":1, "w":2, "Ġ":3, "lo":4, "low":5, "h":6, "i":7, "hi":8},
                "merges": ["l o", "lo w", "h i"]
            }
        }"#;
        Tokenizer::from_json_str(json).unwrap()
    }

    #[test]
    fn encode_merges() {
        let t = tiny_tokenizer();
        assert_eq!(t.encode("low"), vec![5]);
        assert_eq!(t.encode("hi"), vec![8]);
        assert_eq!(t.encode("lo w"), vec![4, 3, 2]); // "lo" + espace Ġ + "w"
    }

    #[test]
    fn decode_roundtrip() {
        let t = tiny_tokenizer();
        let ids = t.encode("hi low");
        assert_eq!(t.decode(&ids), "hi low");
    }
}
