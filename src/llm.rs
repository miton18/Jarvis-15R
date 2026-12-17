//! LLM local : moteur custom (engine) + tokenizer BPE + boucle chat avec tools.
//! Feature `llm` (nécessite un .bin modèle + tokenizer.json). Sans la feature,
//! l'agent retombe sur son stub (tests host).

use crate::engine::{Config, KvCache, Model};
use crate::tokenizer::Tokenizer;
use crate::tools::parse_tool_calls;

pub struct LlmEngine {
    pub model: Model,
    pub tokenizer: Tokenizer,
    pub max_seq: usize,
}

impl LlmEngine {
    pub fn new(model_bin: &str, tokenizer_json: &str, cfg: Config) -> Result<Self, String> {
        let model = Model::load_bin_with_config(model_bin, cfg)?;
        let tok_str = std::fs::read_to_string(tokenizer_json).map_err(|e| e.to_string())?;
        let tokenizer = Tokenizer::from_json_str(&tok_str)?;
        let max_seq = model.cfg.max_seq;
        Ok(LlmEngine { model, tokenizer, max_seq })
    }

    /// Chat : prompt utilisateur -> texte généré (greedy). Le system prompt
    /// (personnalité + schéma des tools) est passé par l'appelant.
    pub fn chat(&self, system: &str, user: &str, max_new: usize) -> Result<String, String> {
        let prompt = format!("<|system|>{system}<|user|>{user}<|assistant|>");
        let ids: Vec<usize> = self.tokenizer.encode(&prompt).into_iter().map(|t| t as usize).collect();
        if ids.len() >= self.max_seq {
            return Err("prompt trop long".into());
        }
        let out = self.model.generate(&ids, max_new, 0.0, 1.0, 42);
        let out_u32: Vec<u32> = out.iter().map(|&t| t as u32).collect();
        Ok(self.tokenizer.decode(&out_u32))
    }

    /// Chat avec stop sur un token (ex. <|end|>) et renvoi des tool calls parsés.
    pub fn chat_tools(&self, system: &str, user: &str, max_new: usize) -> Result<(String, Vec<crate::tools::ToolCall>), String> {
        let text = self.chat(system, user, max_new)?;
        let calls = parse_tool_calls(&text).unwrap_or_default();
        Ok((text, calls))
    }
}

/// Construit le system prompt : personnalité + schéma des tools.
pub fn build_system_prompt() -> String {
    format!(
        "{}\nOutils disponibles (réponds par un bloc ```json avec tool_calls) :\n{}",
        crate::personality::SYSTEM_PROMPT,
        crate::tools::tools_schema()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn system_prompt_has_tools() {
        let p = build_system_prompt();
        assert!(p.contains("media_local"));
        assert!(p.contains("home_assistant"));
        assert!(p.contains("pince-sans-rire"));
    }
}
