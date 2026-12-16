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

## Wake word custom « Jarvis » — 100 % fait maison, aucun service tiers

Pipeline pur Rust : **MFCC (FFT radix-2, filtres mel, DCT-II) + DTW** contre des
templates que TU enregistres en disant « jarvis » (enrollment on-device).

1. Dans l'app, lance l'enrollment (5 échantillons de « jarvis") → `nativeEnrollTemplate`
   sauvegarde dans `files/templates.json`
2. Au démarrage, `nativeInitWakeWord(templatesPath)` charge les templates
3. Chaque fenêtre de 1,3 s du micro est comparée par DTW ; seuil ajustable
4. Sans templates enrollés, fallback automatique : détecteur par énergie (pur Rust)

## STT local (whisper.cpp)

- Modèle ggml (ex. `ggml-base.bin`, ~150 Mo) placé dans `android/app/src/main/assets/`
- Build : `cargo ndk build --target aarch64-linux-android --release --features stt`
- Au hotword, `WakeWordService` enregistre ~4 s, puis `nativeTranscribe` (whisper local, français)
  envoie le texte à `JarvisVoiceService.onTranscript` → cœur Rust → réponse
- Sans la feature/modèle, stub STT (tests host)

## TTS local (Piper) — voix « majordome »

- Voix : `fr_FR-tom-medium` (Piper, Hugging Face rhasspy/piper-voices) → `fr_FR-tom-medium.onnx` + `.json` dans `assets/`
- Timbre Jarvis : `length_scale=1.12` (débit posé) + `noise_scale=0.55` dans `src/tts.rs`
- Build : `cargo ndk build --target aarch64-linux-android --release --features tts`
- Lecture via `AudioTrack` (PCM16), fallback `TextToSpeech` Android si assets absents

Le service `WakeWordService` copie le `.ppn` dans le stockage interne et l'initialise
via `nativeInitWakeWord` ; chaque frame micro est passée à Porcupine (`process`).

## Install depuis le téléphone (sans rien builder)

Un workflow GitHub Actions (`.github/workflows/build-apk.yml`) build l'APK à chaque
push sur `main` (CI vert) :

1. Sur ton téléphone, ouvre `https://github.com/miton18/Jarvis-15R/actions`
2. Dernier run « Build APK » en vert → section **Artifacts** → télécharge `jarvis-apk`
3. Ouvre l'APK téléchargé (zip) → `app-debug.apk`, installe-le (autorise « sources inconnues »)
4. Ouvre l'app → elle demande le rôle assistant + l'accès notifications

## Android : déclarer Jarvis assistant numérique (build manuel)

1. Build du `.so` Rust : `cargo ndk build --target aarch64-linux-android --release`
   (copier `libjarvis.so` dans `android/app/src/main/jniLibs/arm64-v8a/`)
2. Build de l'APK : `cd android && ./gradlew :app:assembleRelease`
3. Install : `adb install app/build/outputs/apk/release/app-release.apk`
4. Ouvrir l'app Jarvis → elle demande le **rôle ASSISTANT** (assistant numérique par défaut),
   ou via *Réglages > Apps > Apps par défaut > Assistant numérique*.

L'appui long sur le bouton power lance alors la session vocale Jarvis
(`JarvisVoiceService`, `VoiceInteractionService`) à la place de Google Assistant.

