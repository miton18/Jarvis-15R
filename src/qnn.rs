//! Pont QNN (feature `qnn`) : offload des GEMM sur le Hexagon NPU du Snapdragon.
//! FFI main sur libQnnHtp.so (dlopen/dlsym, comme pour Porcupine avant).
//! Sans la feature ou sans la lib, tout retombe sur le CPU (matvec f32).

#![cfg(feature = "qnn")]

use std::ffi::{c_char, c_int, c_void, CString};

#[link(name = "dl")]
extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

const RTLD_NOW: c_int = 2;

/// Abstraction GEMM : matvec y = W x. CPU par défaut, NPU via QNN si dispo.
pub enum Gemm {
    Cpu,
    #[cfg(feature = "qnn")]
    Qnn(QnnHandle),
}

#[cfg(feature = "qnn")]
pub struct QnnHandle {
    lib: *mut c_void,
    // pointeurs de fonction QNN résolus au chargement
    get_providers: extern "C" fn(*mut c_void, *mut *mut c_void) -> c_int,
}

#[cfg(feature = "qnn")]
impl QnnHandle {
    /// Charge libQnnHtp.so et résout les symboles. Le graphe .dlc (matmul compilé)
    /// est chargé séparément via QnnModel ; ici on prépare juste l'interface.
    pub fn load() -> Result<Self, String> {
        unsafe {
            let name = CString::new("libQnnHtp.so").unwrap();
            let lib = dlopen(name.as_ptr(), RTLD_NOW);
            if lib.is_null() {
                return Err("libQnnHtp.so introuvable (system lib Snapdragon)".into());
            }
            let sym = |n: &str| -> Result<*mut c_void, String> {
                let c = CString::new(n).unwrap();
                let p = dlsym(lib, c.as_ptr());
                if p.is_null() {
                    Err(format!("symbole {n} absent"))
                } else {
                    Ok(p)
                }
            };
            let get_providers: extern "C" fn(*mut c_void, *mut *mut c_void) -> c_int =
                std::mem::transmute(sym("QnnInterface_getProviders")?);
            Ok(QnnHandle { lib, get_providers })
        }
    }
}

#[cfg(feature = "qnn")]
impl Drop for QnnHandle {
    fn drop(&mut self) {
        // la lib reste mappée (system), on ne dlclose pas.
    }
}

impl Gemm {
    /// Essaie QNN (feature active), sinon CPU.
    pub fn new() -> Self {
        #[cfg(feature = "qnn")]
        if let Ok(h) = QnnHandle::load() {
            return Gemm::Qnn(h);
        }
        Gemm::Cpu
    }

    /// y = W x ; W row-major [out, inp].
    pub fn matvec(&self, w: &[f32], x: &[f32], out: usize, inp: usize) -> Vec<f32> {
        match self {
            Gemm::Cpu => crate::engine::matvec(w, x, out, inp),
            #[cfg(feature = "qnn")]
            Gemm::Qnn(_handle) => {
                // TODO: exécuter le graphe .dlc précompilé (matmul INT4) via
                // QnnModel_execute ; en attendant, fallback CPU (sûr).
                crate::engine::matvec(w, x, out, inp)
            }
        }
    }
}
