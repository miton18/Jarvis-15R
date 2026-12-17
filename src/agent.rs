//! Boucle agent minimale : transcription -> wake word -> outils -> réponse.

use crate::personality::system_message;
use crate::tools::{parse_tool_calls, registry, Tool};
use crate::wakeword::{is_wake_word, strip_wake_word};

pub struct Agent {
    tools: Vec<Box<dyn Tool>>,
    pub history: Vec<String>,
}

impl Agent {
    pub fn new() -> Self {
        Agent {
            tools: registry(),
            history: vec![system_message()],
        }
    }

    /// Traite une transcription STT. Retourne la réponse textuelle de Jarvis.
    /// Le LLM n'est pas encore branché : le moteur d'inférence custom arrive ensuite.
    pub fn respond(&mut self, transcript: &str) -> String {
        if !is_wake_word(transcript) {
            return String::new(); // ignore, le wake word n'a pas été dit
        }
        let command = strip_wake_word(transcript);
        self.history.push(format!("user: {command}"));
        let reply = self.run_model_stub(&command);
        self.history.push(format!("assistant: {reply}"));
        reply
    }

    /// Stub du modèle : détecte un appel d'outil dans la commande et l'exécute.
    fn run_model_stub(&mut self, command: &str) -> String {
        #[cfg(feature = "llm")]
        {
            if let Some(engine) = llm_engine() {
                let sys = crate::llm::build_system_prompt();
                match engine.chat_tools(&sys, command, 128) {
                    Ok((text, calls)) if !calls.is_empty() => {
                        for call in calls {
                            if let Some(tool) = self.tools.iter().find(|t| t.name() == call.name) {
                                return match tool.execute(&call.arguments) {
                                    Ok(out) => format!("Très bien. {out}"),
                                    Err(e) => format!("Je n'ai pas pu exécuter ça : {e}"),
                                };
                            }
                        }
                        return text;
                    }
                    Ok((text, _)) => return text,
                    Err(e) => return format!("[llm indisponible: {e}]"),
                }
            }
        }
        if let Ok(calls) = parse_tool_calls(command) {
            for call in calls {
                if let Some(tool) = self.tools.iter().find(|t| t.name() == call.name) {
                    return match tool.execute(&call.arguments) {
                        Ok(out) => format!("Très bien. {out}"),
                        Err(e) => format!("Je n'ai pas pu exécuter ça : {e}"),
                    };
                }
            }
        }
        format!("Compris. \"{command}\" — noté.")
    }
}

impl Default for Agent {
    fn default() -> Self {
        Self::new()
    }
}

/// Engine LLM global (feature `llm`), construit depuis les env
/// JARVIS_MODEL_BIN / JARVIS_TOKENIZER / JARVIS_CONFIG_JSON.
#[cfg(feature = "llm")]
fn llm_engine() -> Option<&'static crate::llm::LlmEngine> {
    use std::sync::OnceLock;
    static ENGINE: OnceLock<Option<crate::llm::LlmEngine>> = OnceLock::new();
    ENGINE.get_or_init(|| {
        let bin = std::env::var("JARVIS_MODEL_BIN").ok()?;
        let tok = std::env::var("JARVIS_TOKENIZER").ok()?;
        let cfg = std::env::var("JARVIS_CONFIG_JSON")
            .ok()
            .and_then(|s| {
                let v: serde_json::Value = serde_json::from_str(&s).ok()?;
                Some(crate::engine::Config {
                    vocab: v["vocab"].as_u64()? as usize,
                    n_embd: v["n_embd"].as_u64()? as usize,
                    n_layers: v["n_layers"].as_u64()? as usize,
                    n_heads: v["n_heads"].as_u64()? as usize,
                    n_kv_heads: v["n_kv_heads"].as_u64()? as usize,
                    n_ff: v["n_ff"].as_u64()? as usize,
                    rope_base: v["rope_base"].as_f64()? as f32,
                    max_seq: v["max_seq"].as_u64()? as usize,
                })
            })
            .unwrap_or(crate::engine::Config {
                vocab: 0, n_embd: 0, n_layers: 0, n_heads: 0, n_kv_heads: 0, n_ff: 0,
                rope_base: 10000.0, max_seq: 4096,
            });
        crate::llm::LlmEngine::new(&bin, &tok, cfg).ok()
    }).as_ref()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ignores_without_wake_word() {
        let mut a = Agent::new();
        assert_eq!(a.respond("allume la cuisine"), "");
    }

    #[test]
    fn responds_after_wake_word() {
        let mut a = Agent::new();
        let r = a.respond("Jarvis, allume la cuisine");
        assert!(r.contains("Compris"));
    }

    #[test]
    fn executes_tool_call() {
        let mut a = Agent::new();
        let r = a.respond(
            r#"Jarvis ```json {"tool_calls":[{"name":"spotify","arguments":{"action":"play"}}]} ```"#,
        );
        assert!(r.contains("[stub spotify]"));
        assert!(r.starts_with("Très bien."));
    }

    #[test]
    fn history_keeps_system_prompt_first() {
        let mut a = Agent::new();
        a.respond("Jarvis test");
        assert!(a.history[0].starts_with("system: "));
        assert!(a.history.len() >= 3);
    }
}
