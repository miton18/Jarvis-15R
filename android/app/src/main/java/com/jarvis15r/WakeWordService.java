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

    static native void nativeInitWakeWord(String ppnPath);
    static native boolean nativeFeedAudio(short[] samples);

    /** Copie le .ppn custom + les params Porcupine depuis les assets. */
    private String installWakeWordModel() {
        try {
            copyAsset("jarvis.ppn");
            copyAsset("pv_porcupine_params.pv");
            return new java.io.File(getFilesDir(), "jarvis.ppn").getAbsolutePath();
        } catch (java.io.IOException e) {
            return null; // fallback détecteur énergie côté Rust
        }
    }

    private void copyAsset(String name) throws java.io.IOException {
        java.io.File out = new java.io.File(getFilesDir(), name);
        try (java.io.InputStream in = getAssets().open(name);
             java.io.FileOutputStream fos = new java.io.FileOutputStream(out)) {
            in.transferTo(fos);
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

        String ppn = installWakeWordModel();
        if (ppn != null) nativeInitWakeWord(ppn);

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
                // Hotword détecté : on ouvre la session vocale.
                startService(new Intent(this, JarvisVoiceService.class));
            }
        }
        recorder.stop();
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
