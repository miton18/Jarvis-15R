// Pont JNI minimal : délègue au .so Rust. Aucun framework.
#include <jni.h>

extern "C" JNIEXPORT jstring JNICALL
Java_com_jarvis15r_JarvisVoiceService_nativeRespond(JNIEnv* env, jobject /*thiz*/, jstring input) {
    // Le .so Rust exporte la même symbole ; on forward via dlopen natif.
    // Ici on appelle directement la fonction Rust linkée (même symbole Rust JNI).
    extern jstring rust_respond(JNIEnv*, jstring);
    return rust_respond(env, input);
}
