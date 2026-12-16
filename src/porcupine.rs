//! Binding FFI écrit à la main sur libpv_porcupine.so (moteur Picovoice).
//! Zéro crate externe : dlopen/dlsym déclarés à la main, symboles pv_* résolus
//! au runtime. Compilé uniquement avec la feature `porcupine`.

#![cfg(feature = "porcupine")]

use std::ffi::{c_char, c_float, c_int, c_void, CString};

#[link(name = "dl")]
extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

const RTLD_NOW: c_int = 2;

type PvHandle = *mut c_void;

struct PvApi {
    frame_length: extern "C" fn() -> c_int,
    sample_rate: extern "C" fn() -> c_int,
    init: extern "C" fn(
        access_key: *const c_char,
        model_path: *const c_char,
        num_keywords: c_int,
        keyword_paths: *const *const c_char,
        sensitivities: *const c_float,
        object: *mut PvHandle,
    ) -> c_int,
    process: extern "C" fn(handle: PvHandle, pcm: *const i16, keyword_index: *mut c_int) -> c_int,
    delete: extern "C" fn(handle: PvHandle) -> c_int,
}

pub struct Porcupine {
    api: PvApi,
    handle: PvHandle,
    frame_length: usize,
}

impl Porcupine {
    /// Charge la lib, initialise avec un mot custom (.ppn) + clé d'accès Picovoice.
    pub fn new(access_key: &str, model_params_path: &str, ppn_path: &str, sensitivity: f32) -> Result<Self, String> {
        unsafe {
            let lib_name = CString::new("libpv_porcupine.so").unwrap();
            let lib = dlopen(lib_name.as_ptr(), RTLD_NOW);
            if lib.is_null() {
                return Err("libpv_porcupine.so introuvable (à placer dans jniLibs)".into());
            }
            let sym = |name: &str| -> Result<*mut c_void, String> {
                let n = CString::new(name).unwrap();
                let p = dlsym(lib, n.as_ptr());
                if p.is_null() {
                    Err(format!("symbole {name} absent"))
                } else {
                    Ok(p)
                }
            };
            let api = PvApi {
                frame_length: std::mem::transmute(sym("pv_porcupine_frame_length")?),
                sample_rate: std::mem::transmute(sym("pv_porcupine_sample_rate")?),
                init: std::mem::transmute(sym("pv_porcupine_init")?),
                process: std::mem::transmute(sym("pv_porcupine_process")?),
                delete: std::mem::transmute(sym("pv_porcupine_delete")?),
            };
            if (api.sample_rate)() != 16000 {
                return Err("sample rate Porcupine != 16000".into());
            }
            let access = CString::new(access_key).map_err(|e| e.to_string())?;
            let model = CString::new(model_params_path).map_err(|e| e.to_string())?;
            let ppn = CString::new(ppn_path).map_err(|e| e.to_string())?;
            let paths = [ppn.as_ptr()];
            let sens = [sensitivity.clamp(0.0, 1.0)];
            let mut handle: PvHandle = std::ptr::null_mut();
            let rc = (api.init)(
                access.as_ptr(),
                model.as_ptr(),
                1,
                paths.as_ptr(),
                sens.as_ptr(),
                &mut handle,
            );
            if rc != 0 || handle.is_null() {
                return Err(format!("pv_porcupine_init a échoué (rc={rc})"));
            }
            let frame_length = (api.frame_length)() as usize;
            Ok(Porcupine {
                api,
                handle,
                frame_length,
            })
        }
    }

    pub fn frame_length(&self) -> usize {
        self.frame_length
    }

    /// Traite une frame de frame_length() échantillons ; Some(idx) si hotword.
    pub fn process(&self, pcm: &[i16]) -> Option<i32> {
        debug_assert_eq!(pcm.len(), self.frame_length);
        let mut idx: c_int = -1;
        let rc = unsafe { (self.api.process)(self.handle, pcm.as_ptr(), &mut idx) };
        if rc == 0 && idx >= 0 {
            Some(idx as i32)
        } else {
            None
        }
    }
}

impl Drop for Porcupine {
    fn drop(&mut self) {
        unsafe {
            (self.api.delete)(self.handle);
        }
    }
}

// Sécurité : le handle Porcupine est utilisé derrière un Mutex côté appelant.
unsafe impl Send for Porcupine {}
