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

    private TextToSpeech tts;

    @Override
    public void onReady() {
        super.onReady();
        tts = new TextToSpeech(getApplicationContext(), status -> {
            if (status == TextToSpeech.SUCCESS) {
                tts.setLanguage(Locale.FRENCH);
            }
        });
        // Ouvre la session vocale (appui long bouton power -> ici).
        showSession(Bundle.EMPTY, true);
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
        if (reply != null && !reply.isEmpty() && tts != null) {
            tts.speak(reply, TextToSpeech.QUEUE_FLUSH, null, "jarvis-reply");
        }
    }
}
