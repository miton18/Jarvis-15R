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

## Wake word custom « Jarvis » (Porcupine)

Le plus perf/fiable pour un mot custom : moteur **Porcupine** (Picovoice).

1. Crée le mot « jarvis » dans la [Picovoice Console](https://console.picovoice.ai/) → télécharge `jarvis.ppn` + `pv_porcupine_params.pv`, note ta **AccessKey**
2. Place les deux fichiers dans `android/app/src/main/assets/`, et `libpv_porcupine.so` (arm64) dans `android/app/src/main/jniLibs/arm64-v8a/`
3. Build : `PORCUPINE_ACCESS_KEY=ta_cle cargo ndk build --target aarch64-linux-android --release --features porcupine`
   (le binding est un FFI main sur la lib native, aucune crate)
4. Sans le `.ppn` ou sans la feature, fallback automatique : détecteur par énergie (pur Rust)

Le service `WakeWordService` copie le `.ppn` dans le stockage interne et l'initialise
via `nativeInitWakeWord` ; chaque frame micro est passée à Porcupine (`process`).

## Android : déclarer Jarvis assistant numérique

1. Build du `.so` Rust : `cargo ndk build --target aarch64-linux-android --release`
   (copier `libjarvis.so` dans `android/app/src/main/jniLibs/arm64-v8a/`)
2. Build de l'APK : `cd android && ./gradlew :app:assembleRelease`
3. Install : `adb install app/build/outputs/apk/release/app-release.apk`
4. Ouvrir l'app Jarvis → elle demande le **rôle ASSISTANT** (assistant numérique par défaut),
   ou via *Réglages > Apps > Apps par défaut > Assistant numérique*.

L'appui long sur le bouton power lance alors la session vocale Jarvis
(`JarvisVoiceService`, `VoiceInteractionService`) à la place de Google Assistant.

