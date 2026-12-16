//! Pont JNI minimal, écrit à la main (aucune crate externe).
//! Compilé uniquement pour la cible Android ; le cœur reste testable sur host.
//!
//! Convention : Java_com_jarvis15r_JarvisVoiceService_nativeRespond côté Java,
//! `rust_respond` exporté pour le bridge C++.

#![cfg(target_os = "android")]

use crate::agent::Agent;
use crate::stt::{StubTranscriber, Transcriber};
#[cfg(feature = "stt")]
use crate::stt::WhisperTranscriber;
use crate::wakeword_audio::{DtwHotword, EnergyHotword, HotwordDetector, WakeWordEngine};
use std::ffi::{c_char, c_void};
use std::os::raw::c_uchar;
use std::sync::Mutex;

type JNIEnvPtr = *const *const c_void;
type JString = *const c_void;
type JClass = *const c_void;
type JShortArray = *const c_void;

// Indices JNI supplémentaires pour les tableaux de short.
const IDX_GET_SHORT_ARRAY_ELEMENTS: usize = 184;
const IDX_RELEASE_SHORT_ARRAY_ELEMENTS: usize = 185;

// Indices dans la table de fonctions JNI (stable, spécifiée par le JNI spec).
const IDX_GET_STRING_UTF_CHARS: usize = 169;
const IDX_RELEASE_STRING_UTF_CHARS: usize = 170;
const IDX_NEW_STRING_UTF: usize = 167;

static AGENT: Mutex<Option<Agent>> = Mutex::new(None);
static WAKE_ENGINE: Mutex<Option<WakeWordEngine<Box<dyn HotwordDetector>>>> = Mutex::new(None);
static STT: Mutex<Option<Box<dyn Transcriber + Send>>> = Mutex::new(None);

/// Construit le transcripteur : Whisper local (feature `stt`) ou stub.
fn build_transcriber(model_path: Option<String>) -> Box<dyn Transcriber + Send> {
    #[cfg(feature = "stt")]
    if let Some(path) = model_path {
        if let Ok(t) = WhisperTranscriber::new(&path) {
            return Box::new(t);
        }
    }
    Box::new(StubTranscriber)
}

/// Construit le détecteur : DTW sur templates enrollés (fichier JSON) si
/// disponible, sinon fallback énergie.
fn build_detector(templates_path: Option<String>) -> Box<dyn HotwordDetector> {
    if let Some(path) = templates_path {
        if let Ok(d) = DtwHotword::new(&path) {
            if !d.spotter().templates.is_empty() {
                return Box::new(d);
            }
        }
    }
    Box::new(EnergyHotword::new())
}

unsafe fn get_string_utf(env: JNIEnvPtr, s: JString) -> Option<String> {
    let table = *env;
    let f: extern "C" fn(JNIEnvPtr, JString, *mut c_uchar) -> *const c_char =
        std::mem::transmute(*table.add(IDX_GET_STRING_UTF_CHARS));
    let ptr = f(env, s, std::ptr::null_mut());
    if ptr.is_null() {
        return None;
    }
    let cstr = std::ffi::CStr::from_ptr(ptr);
    let out = cstr.to_string_lossy().into_owned();
    let rel: extern "C" fn(JNIEnvPtr, JString, *const c_char) =
        std::mem::transmute(*table.add(IDX_RELEASE_STRING_UTF_CHARS));
    rel(env, s, ptr);
    Some(out)
}

unsafe fn new_string_utf(env: JNIEnvPtr, s: &str) -> JString {
    let table = *env;
    let f: extern "C" fn(JNIEnvPtr, *const c_char) -> JString =
        std::mem::transmute(*table.add(IDX_NEW_STRING_UTF));
    let c = std::ffi::CString::new(s).unwrap_or_default();
    f(env, c.as_ptr())
}

fn respond(transcript: &str) -> String {
    let mut guard = AGENT.lock().unwrap();
    let agent = guard.get_or_insert_with(Agent::new);
    agent.respond(transcript)
}

#[no_mangle]
pub extern "C" fn rust_respond(env: JNIEnvPtr, input: JString) -> JString {
    unsafe {
        let Some(text) = get_string_utf(env, input) else {
            return std::ptr::null();
        };
        let reply = respond(&text);
        new_string_utf(env, &reply)
    }
}

/// Appelé par le service Android à chaque bloc micro (PCM16 16 kHz mono).
/// Retourne true si le hotword "jarvis" est détecté.
/// Initialise le moteur de wake word avec le chemin du fichier de templates
/// enrollés (templates.json). Appelé au démarrage du service.
#[no_mangle]
pub extern "C" fn Java_com_jarvis15r_WakeWordService_nativeInitWakeWord(
    env: JNIEnvPtr,
    _class: JClass,
    templates_path: JString,
) {
    unsafe {
        if let Some(path) = get_string_utf(env, templates_path) {
            let mut guard = WAKE_ENGINE.lock().unwrap();
            *guard = Some(WakeWordEngine::new(build_detector(Some(path))));
        }
    }
}

/// Enrolle un échantillon de l'utilisateur disant « jarvis » (enrollment on-device).
/// Le pcm doit faire ~1,5 s. Ajoute le template et persiste dans templates_path.
#[no_mangle]
pub extern "C" fn Java_com_jarvis15r_WakeWordService_nativeEnrollTemplate(
    env: JNIEnvPtr,
    _class: JClass,
    templates_path: JString,
    samples: JShortArray,
) -> bool {
    unsafe {
        let Some(path) = get_string_utf(env, templates_path) else {
            return false;
        };
        let table = *env;
        let get: extern "C" fn(JNIEnvPtr, JShortArray, *mut c_uchar) -> *mut i16 =
            std::mem::transmute(*table.add(IDX_GET_SHORT_ARRAY_ELEMENTS));
        let len: extern "C" fn(JNIEnvPtr, JShortArray) -> i32 =
            std::mem::transmute(*table.add(171)); // GetArrayLength
        let ptr = get(env, samples, std::ptr::null_mut());
        if ptr.is_null() {
            return false;
        }
        let n = len(env, samples) as usize;
        let pcm = std::slice::from_raw_parts(ptr, n).to_vec();
        let rel: extern "C" fn(JNIEnvPtr, JShortArray, *mut i16, i32) =
            std::mem::transmute(*table.add(IDX_RELEASE_SHORT_ARRAY_ELEMENTS));
        rel(env, samples, ptr, 0);

        let mut spotter = crate::keyword::KeywordSpotter::load(&path).unwrap_or_else(|_| {
            crate::keyword::KeywordSpotter::new(60.0)
        });
        spotter.enroll(&pcm);
        let ok = spotter.save(&path).is_ok();
        // recharge le moteur avec les nouveaux templates
        if ok {
            let mut guard = WAKE_ENGINE.lock().unwrap();
            if let Ok(d) = DtwHotword::new(&path) {
                *guard = Some(WakeWordEngine::new(d));
            }
        }
        ok
    }
}

/// Initialise le STT local avec le chemin du modèle ggml (assets copiés).
#[no_mangle]
pub extern "C" fn Java_com_jarvis15r_WakeWordService_nativeInitStt(
    env: JNIEnvPtr,
    _class: JClass,
    model_path: JString,
) {
    unsafe {
        let path = get_string_utf(env, model_path);
        let mut guard = STT.lock().unwrap();
        *guard = Some(build_transcriber(path));
    }
}

/// Transcrit un buffer PCM16 16 kHz mono en texte (STT local).
#[no_mangle]
pub extern "C" fn Java_com_jarvis15r_WakeWordService_nativeTranscribe(
    env: JNIEnvPtr,
    _class: JClass,
    samples: JShortArray,
) -> JString {
    unsafe {
        let table = *env;
        let get: extern "C" fn(JNIEnvPtr, JShortArray, *mut c_uchar) -> *mut i16 =
            std::mem::transmute(*table.add(IDX_GET_SHORT_ARRAY_ELEMENTS));
        let len: extern "C" fn(JNIEnvPtr, JShortArray) -> i32 =
            std::mem::transmute(*table.add(171)); // GetArrayLength
        let ptr = get(env, samples, std::ptr::null_mut());
        if ptr.is_null() {
            return std::ptr::null();
        }
        let n = len(env, samples) as usize;
        let pcm = std::slice::from_raw_parts(ptr, n).to_vec();
        let rel: extern "C" fn(JNIEnvPtr, JShortArray, *mut i16, i32) =
            std::mem::transmute(*table.add(IDX_RELEASE_SHORT_ARRAY_ELEMENTS));
        rel(env, samples, ptr, 0);

        let guard = STT.lock().unwrap();
        let empty = String::new();
        let text = match guard.as_ref() {
            Some(t) => t.transcribe(&pcm).unwrap_or_else(|e| format!("[erreur stt: {e}]")),
            None => empty,
        };
        new_string_utf(env, &text)
    }
}

#[no_mangle]
pub extern "C" fn Java_com_jarvis15r_WakeWordService_nativeFeedAudio(
    env: JNIEnvPtr,
    _class: JClass,
    samples: JShortArray,
) -> bool {
    unsafe {
        let table = *env;
        let get: extern "C" fn(JNIEnvPtr, JShortArray, *mut c_uchar) -> *mut i16 =
            std::mem::transmute(*table.add(IDX_GET_SHORT_ARRAY_ELEMENTS));
        let ptr = get(env, samples, std::ptr::null_mut());
        if ptr.is_null() {
            return false;
        }
        // longueur du tableau
        let len: extern "C" fn(JNIEnvPtr, JShortArray) -> i32 =
            std::mem::transmute(*table.add(171)); // GetArrayLength
        let n = len(env, samples) as usize;
        let pcm = std::slice::from_raw_parts(ptr, n);
        let detected = {
            let mut guard = WAKE_ENGINE.lock().unwrap();
            let engine = guard.get_or_insert_with(|| WakeWordEngine::new(build_detector(None)));
            engine.feed(pcm)
        };
        let rel: extern "C" fn(JNIEnvPtr, JShortArray, *mut i16, i32) =
            std::mem::transmute(*table.add(IDX_RELEASE_SHORT_ARRAY_ELEMENTS));
        rel(env, samples, ptr, 0);
        detected
    }
}

#[no_mangle]
pub extern "C" fn Java_com_jarvis15r_JarvisVoiceService_nativeRespond(
    env: JNIEnvPtr,
    _class: JClass,
    input: JString,
) -> JString {
    rust_respond(env, input)
}
