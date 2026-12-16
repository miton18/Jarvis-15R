//! Pont JNI minimal, écrit à la main (aucune crate externe).
//! Compilé uniquement pour la cible Android ; le cœur reste testable sur host.
//!
//! Convention : Java_com_jarvis15r_JarvisVoiceService_nativeRespond côté Java,
//! `rust_respond` exporté pour le bridge C++.

#![cfg(target_os = "android")]

use crate::agent::Agent;
use crate::stt::{StubTranscriber, Transcriber};
use crate::tts::{Speaker, StubSpeaker};
#[cfg(feature = "tts")]
use crate::tts::PiperSpeaker;
#[cfg(feature = "stt")]
use crate::stt::WhisperTranscriber;
use crate::wakeword_audio::{DtwHotword, EnergyHotword, HotwordDetector, WakeWordEngine};
use std::ffi::{c_char, c_void, CString};
use std::os::raw::c_uchar;
use std::sync::Mutex;

type JNIEnvPtr = *const *const c_void;
type JString = *const c_void;
type JClass = *const c_void;
type JShortArray = *const c_void;

// Indices JNI (table JNINativeInterface, ordre de jni.h).
const IDX_FIND_CLASS: usize = 6;
const IDX_GET_STATIC_METHOD_ID: usize = 113;
const IDX_CALL_STATIC_OBJECT_METHOD: usize = 114;
const IDX_GET_ARRAY_LENGTH: usize = 171;
const IDX_NEW_SHORT_ARRAY: usize = 178;
const IDX_GET_SHORT_ARRAY_ELEMENTS: usize = 186;
const IDX_RELEASE_SHORT_ARRAY_ELEMENTS: usize = 194;
const IDX_SET_SHORT_ARRAY_REGION: usize = 210;
// Indices JNIInvokeInterface.
const IDX_ATTACH_CURRENT_THREAD: usize = 4;

static JAVA_VM: Mutex<usize> = Mutex::new(0);

#[no_mangle]
pub extern "C" fn JNI_OnLoad(vm: *mut c_void, _reserved: *mut c_void) -> i32 {
    *JAVA_VM.lock().unwrap() = vm as usize;
    0x0001_0006 // JNI_VERSION_1_6
}

/// Appel montant Rust -> Java : MediaControls.command(action).
pub fn call_media_command(action: &str) -> Result<String, String> {
    unsafe {
        let vm_addr = *JAVA_VM.lock().unwrap();
        if vm_addr == 0 {
            return Err("JavaVM non initialisé".into());
        }
        let vm = vm_addr as *mut c_void;
        let invoke = vm as *const *const c_void; // JNIInvokeInterface*
        let attach: extern "C" fn(*mut c_void, *mut *mut c_void, *mut c_void) -> i32 =
            std::mem::transmute(*invoke.add(IDX_ATTACH_CURRENT_THREAD));
        let mut env: JNIEnvPtr = std::ptr::null();
        let rc = attach(vm, &mut env as *mut JNIEnvPtr as *mut *mut c_void, std::ptr::null_mut());
        if rc != 0 || env.is_null() {
            return Err(format!("AttachCurrentThread rc={rc}"));
        }
        let table = env;
        let find_class: extern "C" fn(JNIEnvPtr, *const c_char) -> JClass =
            std::mem::transmute(*table.add(IDX_FIND_CLASS));
        let cls_name = CString::new("com/jarvis15r/MediaControls").unwrap();
        let cls = find_class(env, cls_name.as_ptr());
        if cls.is_null() {
            return Err("MediaControls introuvable".into());
        }
        let get_mid: extern "C" fn(JNIEnvPtr, JClass, *const c_char, *const c_char) -> *mut c_void =
            std::mem::transmute(*table.add(IDX_GET_STATIC_METHOD_ID));
        let mname = CString::new("command").unwrap();
        let msig = CString::new("(Ljava/lang/String;)Ljava/lang/String;").unwrap();
        let mid = get_mid(env, cls, mname.as_ptr(), msig.as_ptr());
        if mid.is_null() {
            return Err("méthode command absente".into());
        }
        let call: extern "C" fn(JNIEnvPtr, JClass, *mut c_void, JString) -> JString =
            std::mem::transmute(*table.add(IDX_CALL_STATIC_OBJECT_METHOD));
        let jaction = new_string_utf(env, action);
        let jres = call(env, cls, mid, jaction);
        if jres.is_null() {
            return Err("réponse Java null".into());
        }
        get_string_utf(env, jres).ok_or("réponse illisible".into())
    }
}

// Indices dans la table de fonctions JNI (stable, spécifiée par le JNI spec).
const IDX_GET_STRING_UTF_CHARS: usize = 169;
const IDX_RELEASE_STRING_UTF_CHARS: usize = 170;
const IDX_NEW_STRING_UTF: usize = 167;

static AGENT: Mutex<Option<Agent>> = Mutex::new(None);
static WAKE_ENGINE: Mutex<Option<WakeWordEngine<Box<dyn HotwordDetector + Send>>>> = Mutex::new(None);
static STT: Mutex<Option<Box<dyn Transcriber + Send>>> = Mutex::new(None);
static TTS: Mutex<Option<Box<dyn Speaker + Send>>> = Mutex::new(None);

fn build_speaker(config_path: Option<String>, model_path: Option<String>) -> Box<dyn Speaker + Send> {
    #[cfg(feature = "tts")]
    if let (Some(cfg), Some(model)) = (config_path, model_path) {
        if let Ok(s) = PiperSpeaker::new(&cfg, &model) {
            return Box::new(s);
        }
    }
    Box::new(StubSpeaker)
}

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
fn build_detector(templates_path: Option<String>) -> Box<dyn HotwordDetector + Send> {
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
    let table = env;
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
    let table = env;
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
        let table = env;
        let get: extern "C" fn(JNIEnvPtr, JShortArray, *mut c_uchar) -> *mut i16 =
            std::mem::transmute(*table.add(IDX_GET_SHORT_ARRAY_ELEMENTS));
        let len: extern "C" fn(JNIEnvPtr, JShortArray) -> i32 =
            std::mem::transmute(*table.add(IDX_GET_ARRAY_LENGTH));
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
                *guard = Some(WakeWordEngine::new(Box::new(d) as Box<dyn HotwordDetector + Send>));
            }
        }
        ok
    }
}

/// Initialise le STT local avec le chemin du modèle ggml (assets copiés).
/// Initialise le TTS local Piper (config JSON + modèle .onnx de la voix).
#[no_mangle]
pub extern "C" fn Java_com_jarvis15r_JarvisVoiceService_nativeInitTts(
    env: JNIEnvPtr,
    _class: JClass,
    config_path: JString,
    model_path: JString,
) {
    unsafe {
        let cfg = get_string_utf(env, config_path);
        let model = get_string_utf(env, model_path);
        let mut guard = TTS.lock().unwrap();
        *guard = Some(build_speaker(cfg, model));
    }
}

/// Synthétise `text` en PCM16 mono ; retourne le sample rate via nativeTtsSampleRate.
#[no_mangle]
pub extern "C" fn Java_com_jarvis15r_JarvisVoiceService_nativeSpeak(
    env: JNIEnvPtr,
    _class: JClass,
    text: JString,
) -> JShortArray {
    unsafe {
        let Some(text) = get_string_utf(env, text) else {
            return std::ptr::null();
        };
        let guard = TTS.lock().unwrap();
        let Some(speaker) = guard.as_ref() else {
            return std::ptr::null();
        };
        let Ok(pcm) = speaker.speak(&text) else {
            return std::ptr::null();
        };
        let table = env;
        let new_arr: extern "C" fn(JNIEnvPtr, i32) -> JShortArray =
            std::mem::transmute(*table.add(IDX_NEW_SHORT_ARRAY));
        let set_region: extern "C" fn(JNIEnvPtr, JShortArray, i32, i32, *const i16) =
            std::mem::transmute(*table.add(IDX_SET_SHORT_ARRAY_REGION));
        let arr = new_arr(env, pcm.len() as i32);
        if !arr.is_null() {
            set_region(env, arr, 0, pcm.len() as i32, pcm.as_ptr());
        }
        arr
    }
}

#[no_mangle]
pub extern "C" fn Java_com_jarvis15r_JarvisVoiceService_nativeTtsSampleRate(
    _env: JNIEnvPtr,
    _class: JClass,
) -> i32 {
    TTS.lock()
        .unwrap()
        .as_ref()
        .map(|s| s.sample_rate() as i32)
        .unwrap_or(16000)
}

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
        let table = env;
        let get: extern "C" fn(JNIEnvPtr, JShortArray, *mut c_uchar) -> *mut i16 =
            std::mem::transmute(*table.add(IDX_GET_SHORT_ARRAY_ELEMENTS));
        let len: extern "C" fn(JNIEnvPtr, JShortArray) -> i32 =
            std::mem::transmute(*table.add(IDX_GET_ARRAY_LENGTH));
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
        let table = env;
        let get: extern "C" fn(JNIEnvPtr, JShortArray, *mut c_uchar) -> *mut i16 =
            std::mem::transmute(*table.add(IDX_GET_SHORT_ARRAY_ELEMENTS));
        let ptr = get(env, samples, std::ptr::null_mut());
        if ptr.is_null() {
            return false;
        }
        // longueur du tableau
        let len: extern "C" fn(JNIEnvPtr, JShortArray) -> i32 =
            std::mem::transmute(*table.add(IDX_GET_ARRAY_LENGTH));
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
