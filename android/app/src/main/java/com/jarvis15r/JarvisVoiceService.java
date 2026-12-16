package com.jarvis15r;

import android.os.Bundle;
import android.service.voice.VoiceInteractionService;
import android.speech.tts.TextToSpeech;
import java.util.Locale;

/**
 * Service d'interaction vocale de Jarvis.
 * Reçoit la voix via VoiceInteractionSession, transcrit (STT local, à brancher),
 * envoie la transcription au cœur Rust via JNI, lit la réponse en TTS local.
 */
public class JarvisVoiceService extends VoiceInteractionService {

    static {
        System.loadLibrary("jarvis-jni");
    }

    /** Appelé depuis le service vers le cœur Rust. */
    static native String nativeRespond(String transcript);
    static native void nativeInitTts(String configPath, String modelPath);
    static native short[] nativeSpeak(String text);
    static native int nativeTtsSampleRate();

    private TextToSpeech ttsFallback;
    private boolean useNativeTts;

    @Override
    public void onReady() {
        super.onReady();
        // TTS local Piper (voix tom-medium pitchée) si les assets sont présents.
        java.io.File cfg = new java.io.File(getFilesDir(), "fr_FR-tom-medium.json");
        java.io.File model = new java.io.File(getFilesDir(), "fr_FR-tom-medium.onnx");
        copyAssetIfExists("fr_FR-tom-medium.json", cfg);
        copyAssetIfExists("fr_FR-tom-medium.onnx", model);
        if (cfg.exists() && model.exists()) {
            nativeInitTts(cfg.getAbsolutePath(), model.getAbsolutePath());
            useNativeTts = true;
        }
        ttsFallback = new TextToSpeech(getApplicationContext(), status -> {
            if (status == TextToSpeech.SUCCESS) ttsFallback.setLanguage(Locale.FRENCH);
        });
        // Ouvre la session vocale (appui long bouton power -> ici).
        showSession(Bundle.EMPTY, true);
    }

    private void copyAssetIfExists(String name, java.io.File out) {
        try (java.io.InputStream in = getAssets().open(name);
             java.io.FileOutputStream fos = new java.io.FileOutputStream(out)) {
            in.transferTo(fos);
        } catch (java.io.IOException ignored) {
        }
    }

    @Override
    public void onHandleVoiceAction(Bundle args) {
        // Point d'entrée de la requête vocale (session ouverte par le service).
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        if (intent != null && intent.hasExtra("transcript")) {
            onTranscript(intent.getStringExtra("transcript"));
        }
        return START_NOT_STICKY;
    }

    /** Reçoit la transcription STT et fait répondre Jarvis (Rust) puis TTS. */
    public void onTranscript(String transcript) {
        String reply = nativeRespond(transcript);
        if (reply == null || reply.isEmpty()) return;
        if (useNativeTts) {
            short[] pcm = nativeSpeak(reply);
            if (pcm != null && pcm.length > 0) {
                playPcm(pcm, nativeTtsSampleRate());
                return;
            }
        }
        if (ttsFallback != null) {
            ttsFallback.speak(reply, TextToSpeech.QUEUE_FLUSH, null, "jarvis-reply");
        }
    }

    /** Lit du PCM16 mono via AudioTrack (TTS local). */
    private void playPcm(short[] pcm, int sampleRate) {
        int minBuf = android.media.AudioTrack.getMinBufferSize(sampleRate,
                android.media.AudioFormat.CHANNEL_OUT_MONO,
                android.media.AudioFormat.ENCODING_PCM_16BIT);
        android.media.AudioTrack track = new android.media.AudioTrack(
                android.media.AudioManager.STREAM_MUSIC, sampleRate,
                android.media.AudioFormat.CHANNEL_OUT_MONO,
                android.media.AudioFormat.ENCODING_PCM_16BIT,
                Math.max(minBuf, pcm.length * 2),
                android.media.AudioTrack.MODE_STREAM);
        track.play();
        track.write(pcm, 0, pcm.length);
        track.stop();
        track.release();
    }
}
