//! Parseur GGUF minimal (header + metadata + infos de tenseurs) et
//! conversion vers le format `.bin` maison de Jarvis.
//! Spec : https://github.com/ggml-org/ggml/blob/master/docs/gguf.md

use std::io::{self, Cursor, Read};

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
pub const JARV_MAGIC: &[u8; 4] = b"JARV";

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    Array(ValueType, Vec<Value>),
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(u32)]
pub enum ValueType {
    U8 = 0,
    I8 = 1,
    U16 = 2,
    I16 = 3,
    U32 = 4,
    I32 = 5,
    F32 = 6,
    Bool = 7,
    Str = 8,
    Array = 9,
    U64 = 10,
    I64 = 11,
    F64 = 12,
}

impl ValueType {
    fn from_u32(v: u32) -> Option<Self> {
        Some(match v {
            0 => Self::U8,
            1 => Self::I8,
            2 => Self::U16,
            3 => Self::I16,
            4 => Self::U32,
            5 => Self::I32,
            6 => Self::F32,
            7 => Self::Bool,
            8 => Self::Str,
            9 => Self::Array,
            10 => Self::U64,
            11 => Self::I64,
            12 => Self::F64,
            _ => return None,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q8_0 = 8,
    Other(u32),
}

impl GgmlType {
    fn from_u32(v: u32) -> Self {
        match v {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            8 => Self::Q8_0,
            other => Self::Other(other),
        }
    }
    pub fn is_supported(&self) -> bool {
        matches!(self, Self::F32 | Self::F16 | Self::Q4_0 | Self::Q8_0)
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    pub offset: u64,
}

impl TensorInfo {
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().product()
    }
}

#[derive(Debug, Clone)]
pub struct Gguf {
    pub version: u32,
    pub metadata: Vec<(String, Value)>,
    pub tensors: Vec<TensorInfo>,
    pub data: Vec<u8>,
}

impl Gguf {
    pub fn parse(bytes: &[u8]) -> io::Result<Gguf> {
        let mut r = Cursor::new(bytes);
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if &magic != GGUF_MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "pas un fichier GGUF"));
        }
        let version = read_u32(&mut r)?;
        let tensor_count = read_u64(&mut r)?;
        let kv_count = read_u64(&mut r)?;

        let mut metadata = Vec::with_capacity(kv_count as usize);
        for _ in 0..kv_count {
            let key = read_string(&mut r)?;
            let vtype = read_u32(&mut r)?;
            let value = read_value(&mut r, vtype)?;
            metadata.push((key, value));
        }

        let alignment = metadata
            .iter()
            .find(|(k, _)| k == "general.alignment")
            .and_then(|(_, v)| match v {
                Value::U32(a) => Some(*a as u64),
                Value::U64(a) => Some(*a),
                _ => None,
            })
            .unwrap_or(32);

        let mut tensors = Vec::with_capacity(tensor_count as usize);
        for _ in 0..tensor_count {
            let name = read_string(&mut r)?;
            let n_dims = read_u32(&mut r)?;
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(read_u64(&mut r)?);
            }
            let ggml_type = GgmlType::from_u32(read_u32(&mut r)?);
            let offset = read_u64(&mut r)?;
            tensors.push(TensorInfo {
                name,
                dims,
                ggml_type,
                offset,
            });
        }

        let header_end = r.position() as usize;
        let aligned = align_up(header_end as u64, alignment) as usize;
        if bytes.len() < aligned {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "header tronqué"));
        }
        let data = bytes[aligned..].to_vec();
        Ok(Gguf {
            version,
            metadata,
            tensors,
            data,
        })
    }

    pub fn tensor_f32(&self, name: &str) -> Option<Vec<f32>> {
        let t = self.tensors.iter().find(|t| t.name == name)?;
        if t.ggml_type != GgmlType::F32 {
            return None;
        }
        let start = t.offset as usize;
        let n = t.n_elements() as usize;
        let bytes = self.data.get(start..start + n * 4)?;
        Some(
            bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
        )
    }
}

pub fn align_up(v: u64, align: u64) -> u64 {
    (v + align - 1) / align * align
}

fn read_u32(r: &mut Cursor<&[u8]>) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64(r: &mut Cursor<&[u8]>) -> io::Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_string(r: &mut Cursor<&[u8]>) -> io::Result<String> {
    let len = read_u64(r)? as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn read_value(r: &mut Cursor<&[u8]>, vtype: u32) -> io::Result<Value> {
    let Some(vt) = ValueType::from_u32(vtype) else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("value type inconnu: {vtype}"),
        ));
    };
    Ok(match vt {
        ValueType::U8 => Value::U8(read_u32(r)? as u8),
        ValueType::I8 => Value::I8(read_u32(r)? as i8),
        ValueType::U16 => Value::U16(read_u32(r)? as u16),
        ValueType::I16 => Value::I16(read_u32(r)? as i16),
        ValueType::U32 => Value::U32(read_u32(r)?),
        ValueType::I32 => Value::I32(read_u32(r)? as i32),
        ValueType::F32 => Value::F32(f32::from_le_bytes({
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            b
        })),
        ValueType::Bool => Value::Bool(read_u32(r)? != 0),
        ValueType::Str => Value::Str(read_string(r)?),
        ValueType::U64 => Value::U64(read_u64(r)?),
        ValueType::I64 => Value::I64(read_u64(r)? as i64),
        ValueType::F64 => Value::F64(f64::from_le_bytes({
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            b
        })),
        ValueType::Array => {
            let elem_type = read_u32(r)?;
            let len = read_u64(r)?;
            let mut items = Vec::with_capacity(len as usize);
            for _ in 0..len {
                items.push(read_value(r, elem_type)?);
            }
            Value::Array(
                ValueType::from_u32(elem_type).unwrap_or(ValueType::U32),
                items,
            )
        }
    })
}

pub const DTYPE_F32: u32 = 0;
pub const DTYPE_Q4: u32 = 1; // INT4 par groupes + scales f32
pub const Q4_GROUP: usize = 32;

/// Quantifie f32 -> INT4 symétrique par groupe de Q4_GROUP (packing 2 valeurs/octet).
/// Retourne (octets packés, scales f32 par groupe).
pub fn quantize_q4(data: &[f32]) -> (Vec<u8>, Vec<f32>) {
    let n_groups = data.len().div_ceil(Q4_GROUP);
    let mut scales = vec![0.0f32; n_groups];
    let mut packed = vec![0u8; data.len().div_ceil(2)];
    for g in 0..n_groups {
        let start = g * Q4_GROUP;
        let end = (start + Q4_GROUP).min(data.len());
        let group = &data[start..end];
        let max_abs = group.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let scale = if max_abs > 0.0 { max_abs / 7.0 } else { 1.0 };
        scales[g] = scale;
        for i in 0..end - start {
            let q = ((group[i] / scale).round() as i32).clamp(-8, 7) + 8; // 0..15
            if i % 2 == 0 {
                packed[start / 2 + i / 2] = (q as u8) & 0x0F;
            } else {
                packed[start / 2 + i / 2] |= (q as u8) << 4;
            }
        }
    }
    (packed, scales)
}

/// Déquantifie un tenseur Q4 (packed + scales) en f32.
pub fn dequantize_q4(packed: &[u8], scales: &[f32], n: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let byte = packed[i / 2];
        let q = if i % 2 == 0 { byte & 0x0F } else { byte >> 4 };
        let v = (q as i32 - 8) as f32 * scales[i / Q4_GROUP];
        out.push(v);
    }
    out
}

/// Convertit un GGUF parsé en `.bin` maison : header JARV + tenseurs.
/// Les matrices 2D F32 sont quantifiées Q4 ; les vecteurs (norms) restent F32.
pub fn to_jarv_bin(gguf: &Gguf) -> io::Result<Vec<u8>> {
    let mut out = Vec::new();
    out.extend_from_slice(JARV_MAGIC);
    out.extend_from_slice(&2u32.to_le_bytes()); // version du format (2 = Q4)
    out.extend_from_slice(&(gguf.tensors.len() as u64).to_le_bytes());
    for t in &gguf.tensors {
        if !t.ggml_type.is_supported() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("type non supporté pour {}", t.name),
            ));
        }
        let name = t.name.as_bytes();
        out.extend_from_slice(&(name.len() as u64).to_le_bytes());
        out.extend_from_slice(name);
        out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        let n = t.n_elements() as usize;
        let start = t.offset as usize;
        let end = start + n * 4;
        let raw = gguf
            .data
            .get(start..end)
            .ok_or_else(|| io::Error::new(io::ErrorKind::UnexpectedEof, "tenseur hors limites"))?;
        let f32s: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();

        let is_matrix = t.dims.len() == 2 && t.ggml_type == GgmlType::F32;
        if is_matrix {
            let (packed, scales) = quantize_q4(&f32s);
            out.extend_from_slice(&DTYPE_Q4.to_le_bytes());
            out.extend_from_slice(&(packed.len() as u64).to_le_bytes());
            out.extend_from_slice(&packed);
            out.extend_from_slice(&(scales.len() as u64).to_le_bytes());
            for s in &scales {
                out.extend_from_slice(&s.to_le_bytes());
            }
        } else {
            out.extend_from_slice(&DTYPE_F32.to_le_bytes());
            out.extend_from_slice(&(raw.len() as u64).to_le_bytes());
            out.extend_from_slice(raw);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_str(out: &mut Vec<u8>, s: &str) {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    }

    /// Construit un GGUF synthétique minimal : 1 metadata, 1 tenseur F32 2x2.
    fn synthetic_gguf() -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(GGUF_MAGIC);
        out.extend_from_slice(&3u32.to_le_bytes()); // version
        out.extend_from_slice(&1u64.to_le_bytes()); // tensor count
        out.extend_from_slice(&1u64.to_le_bytes()); // kv count
        push_str(&mut out, "general.architecture");
        out.extend_from_slice(&8u32.to_le_bytes()); // STRING
        push_str(&mut out, "test");
        // tensor info
        push_str(&mut out, "blk.0.weight");
        out.extend_from_slice(&2u32.to_le_bytes()); // n_dims
        out.extend_from_slice(&2u64.to_le_bytes());
        out.extend_from_slice(&2u64.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes()); // F32
        out.extend_from_slice(&0u64.to_le_bytes()); // offset
        // align 32
        while out.len() % 32 != 0 {
            out.push(0);
        }
        for v in [1.0f32, 2.0, 3.0, 4.0] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    fn parses_synthetic_gguf() {
        let g = Gguf::parse(&synthetic_gguf()).unwrap();
        assert_eq!(g.version, 3);
        assert_eq!(g.metadata[0].0, "general.architecture");
        assert_eq!(g.tensors.len(), 1);
        assert_eq!(g.tensors[0].name, "blk.0.weight");
        assert_eq!(g.tensors[0].dims, vec![2, 2]);
        assert_eq!(g.tensors[0].ggml_type, GgmlType::F32);
    }

    #[test]
    fn reads_f32_tensor_data() {
        let g = Gguf::parse(&synthetic_gguf()).unwrap();
        assert_eq!(g.tensor_f32("blk.0.weight").unwrap(), vec![1.0, 2.0, 3.0, 4.0]);
        assert!(g.tensor_f32("inexistant").is_none());
    }

    #[test]
    fn rejects_bad_magic() {
        assert!(Gguf::parse(b"NOPE....").is_err());
    }

    #[test]
    fn converts_to_jarv_bin() {
        let g = Gguf::parse(&synthetic_gguf()).unwrap();
        let bin = to_jarv_bin(&g).unwrap();
        assert_eq!(&bin[..4], JARV_MAGIC);
        assert_eq!(u32::from_le_bytes(bin[4..8].try_into().unwrap()), 2); // version 2 (Q4)
        assert!(bin.len() < synthetic_gguf().len()); // la matrice 2D est compressée
    }

    #[test]
    fn align_up_works() {
        assert_eq!(align_up(0, 32), 0);
        assert_eq!(align_up(1, 32), 32);
        assert_eq!(align_up(32, 32), 32);
        assert_eq!(align_up(33, 32), 64);
    }

    #[test]
    fn q4_roundtrip_bounded_error() {
        let data: Vec<f32> = (0..100).map(|i| (i as f32 * 0.13 - 6.0).sin()).collect();
        let (packed, scales) = quantize_q4(&data);
        assert!(packed.len() <= data.len() / 2 + 1); // ~4 bits/poids
        let back = dequantize_q4(&packed, &scales, data.len());
        let max_err = data.iter().zip(&back).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let max_abs = data.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        assert!(max_err <= max_abs / 7.0 + 1e-6); // erreur bornée par le scale
    }

    #[test]
    fn q4_scales_positive() {
        let (_, scales) = quantize_q4(&[0.0; 64]);
        assert!(scales.iter().all(|&s| s > 0.0));
    }
}
