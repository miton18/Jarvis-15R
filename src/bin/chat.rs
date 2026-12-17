//! Chat CLI avec le vrai modèle : chat <model.bin> <tokenizer.json> <config.json>
//! Feature `llm` requise. Génère une réponse greedy après un prompt.

#[cfg(feature = "llm")]
fn main() {
    use jarvis::engine::Config;
    use jarvis::llm::{build_system_prompt, LlmEngine};
    use jarvis::tokenizer::Tokenizer;
    use std::io::BufRead;

    let args: Vec<String> = std::env::args().collect();
    if args.len() < 4 {
        eprintln!("usage: chat <model.bin> <tokenizer.json> <config.json>");
        std::process::exit(2);
    }
    let cfg_str = std::fs::read_to_string(&args[3]).expect("config");
    let v: serde_json::Value = serde_json::from_str(&cfg_str).expect("config json");
    let cfg = Config {
        vocab: v["vocab"].as_u64().unwrap() as usize,
        n_embd: v["n_embd"].as_u64().unwrap() as usize,
        n_layers: v["n_layers"].as_u64().unwrap() as usize,
        n_heads: v["n_heads"].as_u64().unwrap() as usize,
        n_kv_heads: v["n_kv_heads"].as_u64().unwrap() as usize,
        n_ff: v["n_ff"].as_u64().unwrap() as usize,
        rope_base: v["rope_base"].as_f64().unwrap() as f32,
        max_seq: v["max_seq"].as_u64().unwrap() as usize,
    };
    eprintln!("chargement modèle {:?} ...", cfg);
    let engine = LlmEngine::new(&args[1], &args[2], cfg).expect("load engine");
    eprintln!("modèle chargé. prompt système prêt.");

    let sys = build_system_prompt();
    let stdin = std::io::stdin();
    for line in stdin.lock().lines() {
        let user = match line {
            Ok(u) => u,
            Err(_) => break,
        };
        let t0 = std::time::Instant::now();
        match engine.chat(&sys, &user, 64) {
            Ok(text) => println!("Jarvis: {text}  ({:.1}s)", t0.elapsed().as_secs_f32()),
            Err(e) => eprintln!("erreur: {e}"),
        }
    }
}

#[cfg(not(feature = "llm"))]
fn main() {
    eprintln!("compiler avec --features llm");
    std::process::exit(2);
}
