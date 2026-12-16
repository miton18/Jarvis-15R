package com.jarvis15r;

import android.app.Activity;
import android.app.role.RoleManager;
import android.content.Intent;
import android.os.Bundle;
import android.provider.Settings;

/** Demande à Android de faire de Jarvis l'assistant numérique par défaut (rôle ASSISTANT). */
public class AssistantRoleActivity extends Activity {
    private static final int REQUEST_ROLE = 1;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        RoleManager rm = getSystemService(RoleManager.class);
        if (rm != null && rm.isRoleAvailable(RoleManager.ROLE_ASSISTANT)
                && !rm.isRoleHeld(RoleManager.ROLE_ASSISTANT)) {
            startActivityForResult(
                rm.createRequestRoleIntent(RoleManager.ROLE_ASSISTANT), REQUEST_ROLE);
        } else {
            // Fallback : réglages système manuels.
            startActivity(new Intent(Settings.ACTION_VOICE_INPUT_SETTINGS));
        }
        // Lance l'écoute continue du hotword (service foreground micro).
        startForegroundService(new Intent(this, WakeWordService.class));
        MediaControls.init(getApplicationContext());
        // Demande aussi l'accès écouteur de notifications (contrôle média local).
        startActivity(new Intent(Settings.ACTION_NOTIFICATION_LISTENER_SETTINGS));
        finish();
    }
}
