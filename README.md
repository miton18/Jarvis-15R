# Jarvis

Assistant IA personnel, 100 % on-device, cible : OnePlus 15R (Snapdragon 8 Gen 5, non rooté).

## Stack

- Moteur d'inférence custom en Rust pur (GGUF → `.bin` INT4 maison), GEMM sur NPU via FFI QNN (`libQnnHtp.so`), reste en NEON.
- Modèle : LFM2.5-1.2B (tool-calling natif) + FunctionGemma 270M comme routeur d'intentions.
- STT : whisper.cpp (whisper-rs) ; TTS : Piper/Kokoro ; audio : AAudio (oboe-rs).
- Wake word : « Jarvis ».
- Personnalité : majordome pince-sans-rire façon Iron Man.

## Tools (skills)

`home_assistant`, `tahoma`, `aldes`, `spotify` — stubs pour l'instant, connecteurs réels à venir.

## Lancer les tests

```sh
cargo test
```
