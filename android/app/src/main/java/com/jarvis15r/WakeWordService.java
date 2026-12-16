package com.jarvis15r;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.Service;
import android.content.Intent;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.MediaRecorder;
import android.os.IBinder;
import android.os.PowerManager;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Service foreground d'écoute continue pour le hotword "Jarvis" (sans root).
 * Micro 16 kHz mono -> blocs PCM -> moteur Rust (nativeFeedAudio).
 * Au hotword détecté, ouvre la session vocale JarvisVoiceService.
 */
public class WakeWordService extends Service {

    private static final String CHANNEL_ID = "jarvis_wakeword";
    private static final int SAMPLE_RATE = 16000;
    private static final int BLOCK = 480; // 30 ms

    static {
        System.loadLibrary("jarvis-jni");
    }

    static native void nativeInitWakeWord(String templatesPath);
    static native void nativeInitStt(String modelPath);
    static native boolean nativeFeedAudio(short[] samples);
    static native boolean nativeEnrollTemplate(String templatesPath, short[] samples);
    static native String nativeTranscribe(short[] samples);

    private String templatesPath() {
        return new java.io.File(getFilesDir(), "templates.json").getAbsolutePath();
    }

    /** Copie le modèle whisper ggml des assets vers le stockage interne. */
    private String installSttModel() {
        try {
            java.io.File out = new java.io.File(getFilesDir(), "ggml-base.bin");
            try (java.io.InputStream in = getAssets().open("ggml-base.bin");
                 java.io.FileOutputStream fos = new java.io.FileOutputStream(out)) {
                in.transferTo(fos);
            }
            return out.getAbsolutePath();
        } catch (java.io.IOException e) {
            return null; // fallback stub STT côté Rust
        }
    }

    private AudioRecord recorder;
    private ExecutorService io;
    private volatile boolean running;
    private PowerManager.WakeLock wakeLock;

    @Override
    public void onCreate() {
        super.onCreate();
        NotificationChannel ch = new NotificationChannel(
                CHANNEL_ID, "Jarvis écoute", NotificationManager.IMPORTANCE_LOW);
        getSystemService(NotificationManager.class).createNotificationChannel(ch);
        startForeground(1, new Notification.Builder(this, CHANNEL_ID)
                .setContentTitle("Jarvis écoute « Jarvis »")
                .setSmallIcon(android.R.drawable.ic_btn_speak_now)
                .setOngoing(true)
                .build());

        PowerManager pm = getSystemService(PowerManager.class);
        wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "jarvis:wakeword");
        wakeLock.acquire();

        nativeInitWakeWord(templatesPath());
        String sttModel = installSttModel();
        if (sttModel != null) nativeInitStt(sttModel);

        int minBuf = AudioRecord.getMinBufferSize(SAMPLE_RATE,
                AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT);
        recorder = new AudioRecord(MediaRecorder.AudioSource.VOICE_RECOGNITION,
                SAMPLE_RATE, AudioFormat.CHANNEL_IN_MONO,
                AudioFormat.ENCODING_PCM_16BIT, Math.max(minBuf, BLOCK * 4));
        io = Executors.newSingleThreadExecutor();
        running = true;
        io.execute(this::listenLoop);
    }

    private void listenLoop() {
        short[] block = new short[BLOCK];
        recorder.startRecording();
        while (running) {
            int n = recorder.read(block, 0, BLOCK);
            if (n <= 0) continue;
            short[] chunk = n == BLOCK ? block : java.util.Arrays.copyOf(block, n);
            if (nativeFeedAudio(chunk)) {
                // Hotword détecté : on enregistre l'énoncé (~4 s) puis on transcrit.
                io.execute(() -> {
                    short[] utterance = recordUtterance(4 * SAMPLE_RATE);
                    String text = nativeTranscribe(utterance);
                    Intent svc = new Intent(this, JarvisVoiceService.class);
                    svc.putExtra("transcript", text);
                    startService(svc);
                });
            }
        }
        recorder.stop();
    }

    /** Enregistre `n` échantillons (utterance) depuis le micro. */
    private short[] recordUtterance(int n) {
        short[] buf = new short[n];
        int offset = 0;
        while (offset < n && running) {
            int r = recorder.read(buf, offset, Math.min(BLOCK, n - offset));
            if (r > 0) offset += r;
        }
        return java.util.Arrays.copyOf(buf, offset);
    }

    @Override
    public void onDestroy() {
        running = false;
        if (io != null) io.shutdownNow();
        if (recorder != null) recorder.release();
        if (wakeLock != null && wakeLock.isHeld()) wakeLock.release();
        super.onDestroy();
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }
}
