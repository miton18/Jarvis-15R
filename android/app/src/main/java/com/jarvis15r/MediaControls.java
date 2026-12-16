package com.jarvis15r;

import android.content.ComponentName;
import android.content.Context;
import android.media.AudioManager;
import android.media.session.MediaController;
import android.media.session.MediaSessionManager;
import android.media.session.PlaybackState;
import android.service.notification.NotificationListenerService;
import java.util.List;

/**
 * Contrôle média LOCAL : pilote la session active (Spotify ou autre) via
 * MediaSession, SANS compte ni cloud. Nécessite l'accès écouteur de
 * notifications (pour lister les sessions actives).
 */
public class MediaControls {

    private static Context appCtx;

    public static void init(Context ctx) {
        appCtx = ctx.getApplicationContext();
    }

    /** Appelé depuis Rust (JNI) : action -> résultat texte. */
    public static String command(String action) {
        if (appCtx == null) return "[media_local indisponible]";
        MediaSessionManager msm = appCtx.getSystemService(MediaSessionManager.class);
        List<MediaController> sessions = msm.getActiveSessions(
                new ComponentName(appCtx, MediaNotificationListener.class));
        if (sessions.isEmpty()) return "[aucune session média active]";
        // Préfère Spotify si présent, sinon la première session.
        MediaController ctrl = sessions.stream()
                .filter(c -> "com.spotify.music".equals(c.getPackageName()))
                .findFirst()
                .orElse(sessions.get(0));
        MediaController.TransportControls tc = ctrl.getTransportControls();
        switch (action) {
            case "play": tc.play(); return "lecture";
            case "pause": tc.pause(); return "pause";
            case "next": tc.skipToNext(); return "piste suivante";
            case "previous": tc.skipToPrevious(); return "piste précédente";
            case "stop": tc.stop(); return "stop";
            case "current": {
                android.media.MediaMetadata md = ctrl.getMetadata();
                if (md == null) return "[métadonnées indisponibles]";
                String title = md.getString(android.media.MediaMetadata.METADATA_KEY_TITLE);
                String artist = md.getString(android.media.MediaMetadata.METADATA_KEY_ARTIST);
                return (title == null ? "?" : title) + " — " + (artist == null ? "?" : artist);
            }
            case "volume": {
                AudioManager am = appCtx.getSystemService(AudioManager.class);
                int max = am.getStreamMaxVolume(AudioManager.STREAM_MUSIC);
                int cur = am.getStreamVolume(AudioManager.STREAM_MUSIC);
                return "volume " + (cur * 100 / Math.max(1, max)) + "%";
            }
            default: return "[action media inconnue: " + action + "]";
        }
    }
}
