package com.jarvis15r;

import android.service.notification.NotificationListenerService;

/** Écouteur de notifications : nécessaire pour lister les sessions média actives. */
public class MediaNotificationListener extends NotificationListenerService {
    @Override
    public void onListenerConnected() {
        super.onListenerConnected();
        MediaControls.init(getApplicationContext());
    }
}
