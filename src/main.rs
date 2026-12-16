//! Entrée CLI (placeholder avant le pipeline audio/STT) :
//! lis des lignes sur stdin, répond quand le wake word "Jarvis" est détecté.

use jarvis::agent::Agent;
use std::io::{self, BufRead, Write};

fn main() {
    let mut agent = Agent::new();
    let stdin = io::stdin();
    println!("Jarvis écoute. (wake word: Jarvis)");
    for line in stdin.lock().lines() {
        let Ok(text) = line else { break };
        let reply = agent.respond(&text);
        if !reply.is_empty() {
            println!("Jarvis: {reply}");
            io::stdout().flush().ok();
        }
    }
}
