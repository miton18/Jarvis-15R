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
