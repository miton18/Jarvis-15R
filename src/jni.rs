//! Pont JNI minimal, écrit à la main (aucune crate externe).
//! Compilé uniquement pour la cible Android ; le cœur reste testable sur host.
//!
//! Convention : Java_com_jarvis15r_JarvisVoiceService_nativeRespond côté Java,
//! `rust_respond` exporté pour le bridge C++.

#![cfg(target_os = "android")]

use crate::agent::Agent;
use std::ffi::{c_char, c_void};
use std::os::raw::c_uchar;
use std::sync::Mutex;

type JNIEnvPtr = *const *const c_void;
type JString = *const c_void;
type JClass = *const c_void;

// Indices dans la table de fonctions JNI (stable, spécifiée par le JNI spec).
const IDX_GET_STRING_UTF_CHARS: usize = 169;
const IDX_RELEASE_STRING_UTF_CHARS: usize = 170;
const IDX_NEW_STRING_UTF: usize = 167;

static AGENT: Mutex<Option<Agent>> = Mutex::new(None);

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

#[no_mangle]
pub extern "C" fn Java_com_jarvis15r_JarvisVoiceService_nativeRespond(
    env: JNIEnvPtr,
    _class: JClass,
    input: JString,
) -> JString {
    rust_respond(env, input)
}
