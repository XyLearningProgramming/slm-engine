use crate::error::Error;
use crate::error::Result;
use std::collections::HashMap;
use std::io::BufReader;
use std::io::Read;
use std::io::Seek;
use std::path::Path;
use std::path::PathBuf;

#[derive(Debug, Clone)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Vec<Value>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    fn as_u32(&self) -> Option<u32> {
        match self {
            Self::U8(v) => Some(u32::from(*v)),
            Self::U16(v) => Some(u32::from(*v)),
            Self::U32(v) => Some(*v),
            Self::I8(v) => u32::try_from(*v).ok(),
            Self::I16(v) => u32::try_from(*v).ok(),
            Self::I32(v) => u32::try_from(*v).ok(),
            Self::U64(v) => u32::try_from(*v).ok(),
            Self::I64(v) => u32::try_from(*v).ok(),
            _ => None,
        }
    }

    fn as_i32(&self) -> Option<i32> {
        match self {
            Self::U8(v) => Some(i32::from(*v)),
            Self::U16(v) => Some(i32::from(*v)),
            Self::I8(v) => Some(i32::from(*v)),
            Self::I16(v) => Some(i32::from(*v)),
            Self::I32(v) => Some(*v),
            Self::U32(v) => i32::try_from(*v).ok(),
            Self::U64(v) => i32::try_from(*v).ok(),
            Self::I64(v) => i32::try_from(*v).ok(),
            _ => None,
        }
    }

    fn as_f32(&self) -> Option<f32> {
        match self {
            Self::F32(v) => Some(*v),
            Self::F64(v) => Some(*v as f32),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub tensor_type: u32,
    pub offset: u64,
}

#[derive(Debug)]
pub struct Gguf {
    metadata: HashMap<String, Value>,
    tensors: Vec<TensorInfo>,
    data_offset: u64,
    path: PathBuf,
    pub(crate) file: std::fs::File,
}

impl Gguf {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = std::fs::File::open(path).map_err(|error| file_error(path, error))?;
        Self::read_header(file, path).map_err(|error| match error {
            Error::Io(error) => file_error(path, error),
            error => error,
        })
    }

    fn read_header(file: std::fs::File, path: &Path) -> Result<Self> {
        let file_len = file.metadata()?.len();
        let r = &mut BufReader::with_capacity(1 << 20, &file);
        let mut budget = HeaderBudget((128 << 20).min(file_len.saturating_mul(32)));
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if magic != *b"GGUF" {
            return Err(Error::Gguf("not a GGUF file".into()));
        }
        let version = read_u32(r)?;
        if version != 3 {
            return Err(Error::Gguf(format!(
                "GGUF version {version}, only 3 is supported"
            )));
        }
        let tensor_count = read_u64(r)?;
        let kv_count = read_u64(r)?;

        let entries = budget.reserve::<(String, Value)>(kv_count)?;
        let mut metadata = HashMap::with_capacity(entries);
        for _ in 0..kv_count {
            let key = read_string(r, &mut budget)?;
            let ty = read_u32(r)?;
            let value = read_value(r, ty, &mut budget, 0)?;
            if metadata.insert(key, value).is_some() {
                return Err(Error::Gguf("duplicate metadata key".into()));
            }
        }

        let mut tensors = Vec::with_capacity(budget.reserve::<TensorInfo>(tensor_count)?);
        for _ in 0..tensor_count {
            let name = read_string(r, &mut budget)?;
            let n_dims = read_u32(r)?;
            if !(1..=4).contains(&n_dims) {
                return Err(Error::Gguf("invalid tensor dimension count".into()));
            }
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(read_u64(r)?);
            }
            let tensor_type = read_u32(r)?;
            let offset = read_u64(r)?;
            tensors.push(TensorInfo {
                name,
                dims,
                tensor_type,
                offset,
            });
        }

        let data_offset = {
            let end = r.stream_position()?;
            let alignment = match metadata.get("general.alignment") {
                Some(value) => match value.as_u32() {
                    Some(alignment) if alignment > 0 => alignment as u64,
                    _ => {
                        return Err(Error::Gguf(
                            "`general.alignment` is not a positive integer".into(),
                        ));
                    }
                },
                None => 32,
            };
            end.div_ceil(alignment) * alignment
        };
        Ok(Self {
            metadata,
            tensors,
            data_offset,
            path: path.to_path_buf(),
            file,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.metadata.get(key)
    }

    fn required(&self, key: &str) -> Result<&Value> {
        self.metadata
            .get(key)
            .ok_or_else(|| Error::Gguf(format!("missing metadata key `{key}`")))
    }

    pub fn string(&self, key: &str) -> Result<&str> {
        match self.required(key)? {
            Value::String(s) => Ok(s),
            v => Err(Error::Gguf(format!("`{key}` is not a string: {v:?}"))),
        }
    }

    pub fn u32(&self, key: &str) -> Result<u32> {
        self.required(key)?
            .as_u32()
            .ok_or_else(|| Error::Gguf(format!("`{key}` is not an integer")))
    }

    pub fn f32(&self, key: &str) -> Result<f32> {
        self.required(key)?
            .as_f32()
            .ok_or_else(|| Error::Gguf(format!("`{key}` is not a float")))
    }

    pub fn string_array(&self, key: &str) -> Result<Vec<&str>> {
        let items = match self.required(key)? {
            Value::Array(items) => items,
            v => return Err(Error::Gguf(format!("`{key}` is not an array: {v:?}"))),
        };
        items
            .iter()
            .map(|v| match v {
                Value::String(s) => Ok(s.as_str()),
                v => Err(Error::Gguf(format!(
                    "`{key}` holds a non-string item: {v:?}"
                ))),
            })
            .collect()
    }

    pub fn i32_array(&self, key: &str) -> Result<Vec<i32>> {
        let items = match self.required(key)? {
            Value::Array(items) => items,
            v => return Err(Error::Gguf(format!("`{key}` is not an array: {v:?}"))),
        };
        items
            .iter()
            .map(|v| {
                v.as_i32()
                    .ok_or_else(|| Error::Gguf(format!("`{key}` holds a non-integer item: {v:?}")))
            })
            .collect()
    }

    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    pub fn data_offset(&self) -> u64 {
        self.data_offset
    }
}

/// An I/O error on `path`, reported with the file's name.
pub(crate) fn file_error(path: &Path, error: std::io::Error) -> Error {
    Error::Gguf(format!("{}: {error}", path.display()))
}

fn read_u8(r: &mut impl Read) -> Result<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b)?;
    Ok(b[0])
}

fn read_bytes<const N: usize>(r: &mut impl Read) -> Result<[u8; N]> {
    let mut b = [0u8; N];
    r.read_exact(&mut b)?;
    Ok(b)
}

fn read_i8(r: &mut impl Read) -> Result<i8> {
    Ok(read_u8(r)? as i8)
}

fn read_u16(r: &mut impl Read) -> Result<u16> {
    Ok(u16::from_le_bytes(read_bytes(r)?))
}

fn read_i16(r: &mut impl Read) -> Result<i16> {
    Ok(i16::from_le_bytes(read_bytes(r)?))
}

fn read_u32(r: &mut impl Read) -> Result<u32> {
    Ok(u32::from_le_bytes(read_bytes(r)?))
}

fn read_i32(r: &mut impl Read) -> Result<i32> {
    Ok(i32::from_le_bytes(read_bytes(r)?))
}

fn read_f32(r: &mut impl Read) -> Result<f32> {
    Ok(f32::from_le_bytes(read_bytes(r)?))
}

fn read_u64(r: &mut impl Read) -> Result<u64> {
    Ok(u64::from_le_bytes(read_bytes(r)?))
}

fn read_i64(r: &mut impl Read) -> Result<i64> {
    Ok(i64::from_le_bytes(read_bytes(r)?))
}

fn read_f64(r: &mut impl Read) -> Result<f64> {
    Ok(f64::from_le_bytes(read_bytes(r)?))
}

// Bound allocations from length fields before reserving memory, including nested arrays.
struct HeaderBudget(u64);

impl HeaderBudget {
    fn reserve<T>(&mut self, count: u64) -> Result<usize> {
        self.0 = count
            .checked_mul(size_of::<T>() as u64)
            .and_then(|bytes| self.0.checked_sub(bytes))
            .ok_or_else(|| Error::Gguf("metadata exceeds the header budget".into()))?;
        Ok(count as usize)
    }
}

fn read_string(r: &mut impl Read, budget: &mut HeaderBudget) -> Result<String> {
    let len = budget.reserve::<u8>(read_u64(r)?)?;
    let mut bytes = vec![0u8; len];
    r.read_exact(&mut bytes)?;
    String::from_utf8(bytes).map_err(|_| Error::Gguf("a string is not valid UTF-8".into()))
}

fn read_value(r: &mut impl Read, ty: u32, budget: &mut HeaderBudget, depth: u8) -> Result<Value> {
    Ok(match ty {
        0 => Value::U8(read_u8(r)?),
        1 => Value::I8(read_i8(r)?),
        2 => Value::U16(read_u16(r)?),
        3 => Value::I16(read_i16(r)?),
        4 => Value::U32(read_u32(r)?),
        5 => Value::I32(read_i32(r)?),
        6 => Value::F32(read_f32(r)?),
        7 => Value::Bool(read_u8(r)? != 0),
        8 => Value::String(read_string(r, budget)?),
        9 => {
            if depth >= 16 {
                return Err(Error::Gguf("metadata arrays nested too deeply".into()));
            }
            let elem_ty = read_u32(r)?;
            let count = read_u64(r)?;
            let mut items = Vec::with_capacity(budget.reserve::<Value>(count)?);
            for _ in 0..count {
                items.push(read_value(r, elem_ty, budget, depth + 1)?);
            }
            Value::Array(items)
        }
        10 => Value::U64(read_u64(r)?),
        11 => Value::I64(read_i64(r)?),
        12 => Value::F64(read_f64(r)?),
        _ => return Err(Error::Gguf(format!("unknown value type {ty}"))),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Seek;
    use std::io::Write;
    use std::path::PathBuf;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering;

    static SEQ: AtomicUsize = AtomicUsize::new(0);

    struct TempPath(PathBuf);

    impl TempPath {
        fn new(extension: &str) -> Self {
            let path = std::env::temp_dir().join(format!(
                "slm-engine-gguf-{}-{}.{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed),
                extension
            ));
            Self(path)
        }
    }

    impl Drop for TempPath {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    fn write_sample(path: &Path, magic: &[u8; 4], version: u32) {
        let mut f = std::fs::File::create(path).unwrap();
        sample_gguf(&mut f, magic, version).unwrap();
        while !f.stream_position().unwrap().is_multiple_of(32) {
            f.write_all(&[0]).unwrap();
        }
    }

    fn put_u8(w: &mut dyn Write, v: u8) -> std::io::Result<()> {
        w.write_all(&[v])
    }

    fn put_u32(w: &mut dyn Write, v: u32) -> std::io::Result<()> {
        w.write_all(&v.to_le_bytes())
    }

    fn put_u64(w: &mut dyn Write, v: u64) -> std::io::Result<()> {
        w.write_all(&v.to_le_bytes())
    }

    fn put_string(w: &mut dyn Write, s: &str) -> std::io::Result<()> {
        put_u64(w, s.len() as u64)?;
        w.write_all(s.as_bytes())
    }

    fn put_pair(
        w: &mut dyn Write,
        key: &str,
        ty: u32,
        value: impl FnOnce(&mut dyn Write) -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        put_string(w, key)?;
        put_u32(w, ty)?;
        value(w)
    }

    fn put_array(
        w: &mut dyn Write,
        elem_ty: u32,
        count: u64,
        value: impl FnOnce(&mut dyn Write) -> std::io::Result<()>,
    ) -> std::io::Result<()> {
        put_u32(w, elem_ty)?;
        put_u64(w, count)?;
        value(w)
    }

    fn sample_gguf(w: &mut dyn Write, magic: &[u8; 4], version: u32) -> std::io::Result<()> {
        w.write_all(magic)?;
        put_u32(w, version)?;
        put_u64(w, 2)?; // tensor count
        put_u64(w, 14)?; // kv count

        put_pair(w, "meta.u8", 0, |w| put_u8(w, 200))?;
        put_pair(w, "meta.i8", 1, |w| put_u8(w, 0xFE))?;
        put_pair(w, "meta.u16", 2, |w| w.write_all(&0xBEEFu16.to_le_bytes()))?;
        put_pair(w, "meta.i16", 3, |w| w.write_all(&(-2i16).to_le_bytes()))?;
        put_pair(w, "meta.u32", 4, |w| put_u32(w, 0xDEAD_BEEF))?;
        put_pair(w, "meta.i32", 5, |w| w.write_all(&7i32.to_le_bytes()))?;
        put_pair(w, "meta.f32", 6, |w| w.write_all(&1.5f32.to_le_bytes()))?;
        put_pair(w, "meta.bool", 7, |w| put_u8(w, 1))?;
        put_pair(w, "meta.string", 8, |w| put_string(w, "qwen35"))?;
        put_pair(w, "meta.u64", 10, |w| put_u64(w, 3_000_000_000))?;
        put_pair(w, "meta.i64", 11, |w| w.write_all(&(-4i64).to_le_bytes()))?;
        put_pair(w, "meta.f64", 12, |w| w.write_all(&2.25f64.to_le_bytes()))?;

        put_pair(w, "meta.i32.array", 9, |w| {
            put_array(w, 5, 3, |w| {
                w.write_all(&[0, 0, 0, 0, 240, 255, 255, 255, 48, 0, 0, 0])
            })
        })?;

        put_pair(w, "meta.string.array", 9, |w| {
            put_array(w, 8, 2, |w| {
                put_string(w, "alpha")?;
                put_string(w, "beta")
            })
        })?;

        put_string(w, "token_embd.weight")?;
        put_u32(w, 2)?;
        put_u64(w, 2)?;
        put_u64(w, 8)?;
        put_u32(w, 0)?;
        put_u64(w, 0)?;

        put_string(w, "output.weight")?;
        put_u32(w, 1)?;
        put_u64(w, 8)?;
        put_u32(w, 1)?;
        put_u64(w, 64)?;

        Ok(())
    }

    #[test]
    fn reads_every_value_type_and_the_tensor_directory() {
        let path = TempPath::new("gguf");
        write_sample(&path.0, b"GGUF", 3);

        let gguf = Gguf::open(&path.0).unwrap();

        assert_eq!(gguf.string("meta.string").unwrap(), "qwen35");
        assert_eq!(gguf.u32("meta.u8").unwrap(), 200);
        assert_eq!(gguf.u32("meta.u16").unwrap(), 0xBEEF);
        assert_eq!(gguf.u32("meta.i32").unwrap(), 7);
        assert_eq!(gguf.u32("meta.u64").unwrap(), 3_000_000_000);
        assert_eq!(gguf.f32("meta.f32").unwrap(), 1.5);
        assert_eq!(gguf.f32("meta.f64").unwrap(), 2.25);
        assert_eq!(gguf.i32_array("meta.i32.array").unwrap(), [0, -16, 48]);
        assert_eq!(
            gguf.string_array("meta.string.array").unwrap(),
            ["alpha", "beta"]
        );
        assert!(matches!(gguf.get("meta.bool"), Some(Value::Bool(true))));
        assert!(matches!(gguf.get("meta.i64"), Some(Value::I64(-4))));
        assert!(matches!(gguf.get("meta.i8"), Some(Value::I8(-2))));

        assert_eq!(gguf.tensors().len(), 2);
        assert_eq!(gguf.tensors()[0].name, "token_embd.weight");
        assert_eq!(gguf.tensors()[0].dims, [2, 8]);
        assert_eq!(gguf.tensors()[0].tensor_type, 0);
        assert_eq!(gguf.tensors()[0].offset, 0);
        assert_eq!(gguf.tensors()[1].name, "output.weight");
        assert_eq!(gguf.tensors()[1].dims, [8]);
        assert_eq!(gguf.tensors()[1].tensor_type, 1);
        assert_eq!(gguf.tensors()[1].offset, 64);

        assert_eq!(
            gguf.data_offset(),
            std::fs::metadata(&path.0).unwrap().len()
        );
    }

    #[test]
    fn rejects_a_wrong_magic() {
        let path = TempPath::new("gguf");
        write_sample(&path.0, b"GGUX", 3);
        assert!(Gguf::open(&path.0).is_err());
    }

    #[test]
    fn rejects_a_wrong_version() {
        let path = TempPath::new("gguf");
        write_sample(&path.0, b"GGUF", 2);
        assert!(Gguf::open(&path.0).is_err());
    }

    #[test]
    fn reports_missing_and_mistyped_keys() {
        let path = TempPath::new("gguf");
        write_sample(&path.0, b"GGUF", 3);
        let gguf = Gguf::open(&path.0).unwrap();
        assert!(gguf.string("meta.no_such_key").is_err());
        assert!(gguf.string("meta.u32").is_err());
        assert!(gguf.f32("meta.string").is_err());
    }

    #[test]
    fn refuses_excessive_header_counts_without_allocating_them() {
        let mut budget = HeaderBudget(1024);
        assert!(read_string(&mut &u64::MAX.to_le_bytes()[..], &mut budget).is_err());
        let mut array = 1u32.to_le_bytes().to_vec();
        array.extend_from_slice(&u64::MAX.to_le_bytes());
        assert!(read_value(&mut &array[..], 9, &mut budget, 0).is_err());
    }

    #[test]
    fn weights_map_the_file_that_supplied_the_header() {
        let path = TempPath::new("gguf");
        let mut data = Vec::new();
        put_u32(&mut data, u32::from_le_bytes(*b"GGUF")).unwrap();
        put_u32(&mut data, 3).unwrap();
        put_u64(&mut data, 0).unwrap();
        put_u64(&mut data, 0).unwrap();
        data.resize(32, 0);
        std::fs::write(&path.0, data).unwrap();
        let gguf = Gguf::open(&path.0).unwrap();
        std::fs::remove_file(&path.0).unwrap();
        crate::weights::Weights::from_gguf(&gguf).unwrap();
    }
}
