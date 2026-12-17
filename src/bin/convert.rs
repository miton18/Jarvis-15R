//! Convertisseur CLI : GGUF -> .bin JARV (format moteur custom).
//! Usage : convert <modele.gguf> <sortie.bin>
//! Écrit aussi <sortie.bin>.json (config déduite) pour load_bin_with_config.

use jarvis::gguf::{to_jarv_bin, Gguf};
use std::env;

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 3 {
        eprintln!("usage: convert <modele.gguf> <sortie.bin>");
        std::process::exit(2);
    }
    let gguf_path = &args[1];
    let out_path = &args[2];

    let bytes = std::fs::read(gguf_path).expect("lecture GGUF");
    let gguf = Gguf::parse(&bytes).expect("parse GGUF");
    println!(
        "GGUF v{} : {} tenseurs, {} metadata",
        gguf.version,
        gguf.tensors.len(),
        gguf.metadata.len()
    );

    let bin = to_jarv_bin(&gguf).expect("conversion .bin");
    std::fs::write(out_path, &bin).expect("écriture .bin");
    println!("écrit {} ({} octets)", out_path, bin.len());

    // Config déduite des tenseurs présents (partielle si modèle incomplet).
    let emb = gguf.tensors.iter().find(|t| t.name == "token_embd.weight");
    let head_dim = 64u64;
    let cfg = serde_json::json!({
        "vocab": emb.map(|t| t.dims[0]).unwrap_or(0),
        "n_embd": emb.map(|t| t.dims[1]).unwrap_or(0),
        "n_layers": gguf.tensors.iter().filter(|t| t.name.starts_with("blk.") && t.name.ends_with("attn_norm.weight")).count() as u64,
        "n_heads": gguf.tensors.iter().find(|t| t.name.ends_with("attn_q.weight")).map(|t| (t.dims[0] / head_dim)).unwrap_or(0),
        "n_kv_heads": gguf.tensors.iter().find(|t| t.name.ends_with("attn_k.weight")).map(|t| (t.dims[0] / head_dim)).unwrap_or(0),
        "n_ff": gguf.tensors.iter().find(|t| t.name.ends_with("ffn_down.weight")).map(|t| t.dims[1]).unwrap_or(0),
        "rope_base": 10000.0,
        "max_seq": 4096,
    });
    let cfg_path = format!("{out_path}.json");
    std::fs::write(&cfg_path, serde_json::to_string_pretty(&cfg).unwrap()).ok();
    println!("config écrite dans {cfg_path}");
}
