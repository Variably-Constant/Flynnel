//! Arrays of numbers as parameters.
//!
//! [`DoublesInPlace`] is the parameter type of the built-in operations, and
//! [`Doubles`] of the other commands that calculate with doubles.
//! [`numbers_into`] makes numbers of any other type of what a
//! script passes. The rest is numbers as bytes, for the commands that copy
//! arrays to and from the memory of a graphics card or of a WebAssembly
//! module: the bytes of a typed array a script passes, and bytes that a read
//! writes as an array of the number type the script names.

use std::ops::Deref;

use pwrs::object::property;
use pwrs::pinned::Primitive;
use pwrs::prelude::*;

use flynnel::backend::{Number, as_bytes, as_bytes_mut};

use crate::host::arg_err;

/// The numbers of an array parameter, as doubles.
///
/// The parameter is declared `object`. For a parameter declared `double[]`,
/// PowerShell converts an array of another type one element at a time, and
/// Windows PowerShell also checks each element of a `double[]`. This type
/// copies a typed array of numbers in one step. An untyped array whose values
/// are numbers of one type, such as `1..1000`, takes two steps, the first
/// into a typed array. A list is read through its own array, and PowerShell
/// converts any other value to a `double[]`, so a command takes the same
/// values as with a parameter declared `double[]`. It also takes an empty
/// array.
#[derive(Clone, Default)]
pub struct Doubles(Vec<f64>);

impl Doubles {
    pub(crate) fn into_vec(self) -> Vec<f64> {
        self.0
    }
}

impl Deref for Doubles {
    type Target = [f64];

    fn deref(&self) -> &[f64] {
        &self.0
    }
}

impl PsTyped for Doubles {
    const CLR_NAME: &'static str = "object";
    const VALUE_TYPE: bool = false;
}

impl FromPs for Doubles {
    fn from_ps(value: &PsObject) -> PsResult<Self> {
        match value.pin::<f64>() {
            Ok(numbers) => Ok(Doubles(numbers.to_vec())),
            Err(refusal) => copied_doubles(value, refusal).map(Doubles),
        }
    }
}

/// A copy of the numbers of `value`, which does not pin as a `double[]`
/// because of `refusal`.
fn copied_doubles(value: &PsObject, refusal: PsError) -> PsResult<Vec<f64>> {
    let type_name = value.type_name()?;
    if type_name == "System.Double[]" {
        return Err(refusal);
    }
    match numbers_into(value, &type_name, &ToDoubles)? {
        Some(numbers) => Ok(numbers),
        None => converted_doubles(value),
    }
}

/// The numbers of an array parameter, which the command uses in the script's
/// own memory when the value is a `double[]`.
///
/// The parameter takes the same values as a [`Doubles`], and the numbers of
/// any other value are copied as they are there.
///
/// A script's array is pinned, which keeps the garbage collector from moving
/// it, only while a command calculates. A command writes its results and
/// messages after that, because a thread can pin an array once at a time and
/// the script can use the array again in the same pipeline.
///
/// A clone has numbers of its own in every case. PWRS clones a command's
/// parameters when it starts the command's job, and the script goes on while
/// the job runs and can change its array.
pub struct DoublesInPlace(Source);

/// Where the numbers of a [`DoublesInPlace`] are.
enum Source {
    /// In a `double[]` of this length.
    Array(PsObject, usize),
    /// In memory of the command's own.
    Own(Vec<f64>),
    /// Nowhere: a job could not copy them, for this reason.
    Refused(PsError),
}

impl DoublesInPlace {
    /// How many numbers there are.
    pub(crate) fn count(&self) -> usize {
        match &self.0 {
            Source::Array(_, count) => *count,
            Source::Own(numbers) => numbers.len(),
            Source::Refused(_) => 0,
        }
    }

    /// What `work` returns for the numbers. No code of the script runs on
    /// this thread until `work` returns.
    pub(crate) fn read<R>(&self, work: impl FnOnce(&[f64]) -> PsResult<R>) -> PsResult<R> {
        match &self.0 {
            Source::Array(array, _) => work(&array.pin::<f64>()?),
            Source::Own(numbers) => work(numbers),
            Source::Refused(refusal) => Err(refused_again(refusal)),
        }
    }

    /// Writes a new array of the numbers after `work` has changed them, as
    /// one object.
    pub(crate) fn write_changed(
        self,
        out: &impl Streams,
        work: impl FnOnce(&mut [f64]) -> PsResult<()>,
    ) -> PsResult<()> {
        match self.0 {
            Source::Array(array, _) => {
                let changed = PsObject::from_slice(&array.pin::<f64>()?)?;
                work(&mut changed.pin::<f64>()?)?;
                out.write_object(&changed)
            }
            Source::Own(mut numbers) => {
                work(&mut numbers)?;
                out.write(PsArray(numbers))
            }
            Source::Refused(refusal) => Err(refusal),
        }
    }
}

/// What `work` returns for the numbers of both operands, which can be one
/// array.
pub(crate) fn read_both<R>(
    left: &DoublesInPlace,
    right: &DoublesInPlace,
    work: impl FnOnce(&[f64], &[f64]) -> PsResult<R>,
) -> PsResult<R> {
    if let (Source::Array(first, _), Source::Array(second, _)) = (&left.0, &right.0) {
        let first = first.pin::<f64>()?;
        return match second.pin::<f64>() {
            Ok(second) => work(&first, &second),
            // PWRS refuses a second pin of one array on a thread.
            Err(refusal) if refusal.error_id == "PwrsArrayPinned" => work(&first, &first),
            Err(refusal) => Err(refusal),
        };
    }
    left.read(|first| right.read(|second| work(first, second)))
}

/// The refusal once more, for a job that uses its parameter again.
fn refused_again(refusal: &PsError) -> PsError {
    PsError::new(refusal.category, &refusal.error_id, &refusal.message)
}

impl Default for DoublesInPlace {
    fn default() -> Self {
        Self(Source::Own(Vec::new()))
    }
}

impl Clone for DoublesInPlace {
    fn clone(&self) -> Self {
        Self(match self.read(|numbers| Ok(numbers.to_vec())) {
            Ok(numbers) => Source::Own(numbers),
            Err(refusal) => Source::Refused(refusal),
        })
    }
}

impl PsTyped for DoublesInPlace {
    const CLR_NAME: &'static str = Doubles::CLR_NAME;
    const VALUE_TYPE: bool = Doubles::VALUE_TYPE;
}

impl FromPs for DoublesInPlace {
    fn from_ps(value: &PsObject) -> PsResult<Self> {
        let count = match value.pin::<f64>() {
            Ok(numbers) => numbers.len(),
            Err(refusal) => return copied_doubles(value, refusal).map(|own| Self(Source::Own(own))),
        };
        Ok(Self(Source::Array(value.clone(), count)))
    }
}

/// A number type that .NET and Rust both have.
pub(crate) trait NetNumber: Number + Primitive + IntoPs {
    /// The type's name in JAX.
    const DTYPE: &'static str;

    /// The nearest double.
    fn double(self) -> f64;
}

macro_rules! net_numbers {
    ($($number:ty => $dtype:literal),+ $(,)?) => {$(
        impl NetNumber for $number {
            const DTYPE: &'static str = $dtype;

            fn double(self) -> f64 {
                self as f64
            }
        }
    )+};
}

net_numbers! {
    u8 => "uint8",
    i8 => "int8",
    u16 => "uint16",
    i16 => "int16",
    u32 => "uint32",
    i32 => "int32",
    u64 => "uint64",
    i64 => "int64",
    f32 => "float32",
    f64 => "float64",
}

/// What a command makes from numbers, whichever type they have.
pub(crate) trait FromNumbers {
    type Made;

    fn made<T: NetNumber>(&self, numbers: &[T]) -> Self::Made;
}

/// The numbers as doubles.
struct ToDoubles;

impl FromNumbers for ToDoubles {
    type Made = Vec<f64>;

    fn made<T: NetNumber>(&self, numbers: &[T]) -> Vec<f64> {
        numbers.iter().map(|&number| number.double()).collect()
    }
}

/// The numbers' bytes, as this computer stores them.
struct ToBytes;

impl FromNumbers for ToBytes {
    type Made = Vec<u8>;

    fn made<T: NetNumber>(&self, numbers: &[T]) -> Vec<u8> {
        as_bytes(numbers).to_vec()
    }
}

/// What `maker` makes from the numbers of `value`: a typed array of numbers,
/// or one number. `None` for anything else.
fn typed_into<M: FromNumbers>(
    value: &PsObject,
    type_name: &str,
    maker: &M,
) -> PsResult<Option<M::Made>> {
    let (element, is_array) = match type_name.strip_suffix("[]") {
        Some(element) => (element, true),
        None => (type_name, false),
    };
    macro_rules! made {
        ($number:ty) => {
            if is_array {
                maker.made(&value.pin::<$number>()?)
            } else {
                maker.made(&[<$number>::from_ps(value)?])
            }
        };
    }
    Ok(Some(match element {
        "System.Byte" => made!(u8),
        "System.SByte" => made!(i8),
        "System.Int16" => made!(i16),
        "System.UInt16" => made!(u16),
        "System.Int32" => made!(i32),
        "System.UInt32" => made!(u32),
        "System.Int64" => made!(i64),
        "System.UInt64" => made!(u64),
        "System.Single" => made!(f32),
        "System.Double" => made!(f64),
        _other => return Ok(None),
    }))
}

/// What `maker` makes from the numbers of `value`: one number, `$true` or
/// `$false` as 1 or 0, a typed array, a list, or an untyped array whose values
/// are numbers of one type. `None` for anything else. `type_name` is the full
/// name of the value's type.
pub(crate) fn numbers_into<M: FromNumbers>(
    value: &PsObject,
    type_name: &str,
    maker: &M,
) -> PsResult<Option<M::Made>> {
    if let Some(made) = typed_into(value, type_name, maker)? {
        return Ok(Some(made));
    }
    let array = match type_name {
        "System.Boolean" => return Ok(Some(maker.made(&[u8::from(bool::from_ps(value)?)]))),
        "System.Object[]" => match of_one_type(value)? {
            Some(array) => array,
            None => return Ok(None),
        },
        list if is_list(list) => value.call("ToArray", &[])?,
        _other => return Ok(None),
    };
    numbers_into(&array, &array.type_name()?, maker)
}

/// Whether the type with this full name is an array with one dimension, or a
/// list.
pub(crate) fn is_array(type_name: &str) -> bool {
    type_name.ends_with("[]") || is_list(type_name)
}

/// Whether the type with this full name is a list, whose `ToArray` returns its
/// values as an array.
fn is_list(type_name: &str) -> bool {
    type_name.starts_with("System.Collections.Generic.List`1[")
        || type_name == "System.Collections.ArrayList"
}

/// A typed copy of `array`, an untyped array, when its values are numbers of
/// one type, or `None`. .NET copies the values in one call.
fn of_one_type(array: &PsObject) -> PsResult<Option<PsObject>> {
    let length = property(array, "Length")?;
    let element = if i32::from_ps(&length)? == 0 {
        "System.Double".to_owned()
    } else {
        let first = array.call("GetValue", &[0_i32.into_ps()?])?;
        if first.is_null() {
            return Ok(None);
        }
        let name = first.type_name()?;
        if name.ends_with("[]") || typed_into(&first, &name, &ToDoubles)?.is_none() {
            return Ok(None);
        }
        name
    };
    let arrays = PsType::from_name("System.Array");
    let element = PsType::from_name("System.Type").call_static("GetType", &[element.into_ps()?])?;
    let typed = arrays.call_static("CreateInstance", &[element, length.clone()])?;
    // A value of another type stops the copy.
    let copied = arrays.call_static("Copy", &[array.clone(), typed.clone(), length]);
    Ok(copied.is_ok().then_some(typed))
}

/// The numbers of `value` after PowerShell has converted it to a `double[]`.
pub(crate) fn converted_doubles(value: &PsObject) -> PsResult<Vec<f64>> {
    let double_array =
        PsType::from_name("System.Type").call_static("GetType", &["System.Double[]".into_ps()?])?;
    let converted = PsType::from_name("System.Management.Automation.LanguagePrimitives")
        .call_static("ConvertTo", &[value.clone(), double_array])
        .map_err(|refused| arg_err(format!("The value is not an array of numbers. {}", refused.message)))?;
    Ok(converted.pin::<f64>()?.to_vec())
}

/// The type of the numbers a read writes.
#[psenum(name = "Flynnel.NumberType")]
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum NumberType {
    /// Unsigned integers of 8 bits, as a byte[].
    #[default]
    Byte,
    /// Signed integers of 8 bits, as an sbyte[].
    SByte,
    /// Signed integers of 16 bits, as a short[].
    Int16,
    /// Unsigned integers of 16 bits, as a ushort[].
    UInt16,
    /// Signed integers of 32 bits, as an int[].
    Int32,
    /// Unsigned integers of 32 bits, as a uint[].
    UInt32,
    /// Signed integers of 64 bits, as a long[].
    Int64,
    /// Unsigned integers of 64 bits, as a ulong[].
    UInt64,
    /// Floating-point numbers of 32 bits, as a float[].
    Single,
    /// Floating-point numbers of 64 bits, as a double[].
    Double,
}

/// The bytes of the numbers in `value`, or `None` when it is not a typed array
/// of numbers. `type_name` is its type's full name.
pub(crate) fn bytes_if_numbers(value: &PsObject, type_name: &str) -> PsResult<Option<Vec<u8>>> {
    if type_name.ends_with("[]") { typed_into(value, type_name, &ToBytes) } else { Ok(None) }
}

/// The bytes of an untyped array that has only [byte] values, or `None` when
/// it has a value of another type.
fn untyped_bytes(array: &PsObject) -> PsResult<Option<Vec<u8>>> {
    let Some(typed) = of_one_type(array)? else { return Ok(None) };
    let type_name = typed.type_name()?;
    let bytes = typed_into(&typed, &type_name, &ToBytes)?;
    Ok(bytes.filter(|bytes| type_name == "System.Byte[]" || bytes.is_empty()))
}

/// The bytes of the array of numbers `value`, which `what` names in a refusal:
/// a parameter with its dash, or an argument of a method.
///
/// PowerShell turns a byte[] that a function returns into an untyped array of
/// [byte] values, or into one [byte], and both are taken as bytes. Any other
/// untyped array is refused, since the size of its numbers is not stated.
///
/// A byte[] costs the two calls a `Vec<u8>` parameter costs. The type's name
/// is read only for a value that does not pin as one.
pub(crate) fn bytes_of(value: &PsObject, what: &str) -> PsResult<Vec<u8>> {
    if value.is_null() {
        return Err(arg_err(format!("{what} is $null")).terminating());
    }
    let refusal = match value.pin::<u8>() {
        Ok(bytes) => return Ok(bytes.to_vec()),
        Err(refusal) => refusal,
    };
    let name = value.type_name()?;
    let bytes = match name.as_str() {
        "System.Byte[]" => return Err(refusal),
        "System.Byte" => Some(vec![u8::from_ps(value)?]),
        "System.Object[]" => untyped_bytes(value)?,
        _typed => bytes_if_numbers(value, &name)?,
    };
    match bytes {
        Some(bytes) => Ok(bytes),
        None => Err(arg_err(format!(
            "{what} takes an array of numbers of one type, such as [byte[]], [int[]] or [float[]], and was \
             given a {name}. Cast it to the type that the reader of its bytes needs, for example [float[]] $numbers"
        ))
        .terminating()),
    }
}

/// [`bytes_of`] for an optional parameter: no bytes when it is unset.
pub(crate) fn bytes_when_given(value: &PsObject, what: &str) -> PsResult<Vec<u8>> {
    if value.is_null() { Ok(Vec::new()) } else { bytes_of(value, what) }
}

/// [`bytes_of`] for each array in `values`.
pub(crate) fn bytes_of_each(values: &[PsObject], what: &str) -> PsResult<Vec<Vec<u8>>> {
    values.iter().map(|value| bytes_of(value, what)).collect()
}

/// Write `len` bytes that `read` fills as one array of `numbers`.
pub(crate) fn write_numbers(
    ps: &Pipeline<'_>,
    numbers: NumberType,
    len: usize,
    read: impl FnOnce(&mut [u8]) -> PsResult<()>,
) -> PsResult<()> {
    macro_rules! write_as {
        ($number:ty) => {{
            let size = size_of::<$number>();
            if !len.is_multiple_of(size) {
                return Err(arg_err(format!(
                    "{len} bytes are not a whole number of numbers of {size} bytes, which -As names"
                ))
                .terminating());
            }
            // `vec!` ends the process when there is no memory, so the memory
            // is reserved once before.
            Vec::<$number>::new().try_reserve_exact(len / size).map_err(|why| {
                let refusal = format!("there is no memory for {len} bytes: {why}");
                PsError::new(ErrorCategory::ResourceUnavailable, "FlynnelMemory", refusal)
                    .terminating()
            })?;
            let mut out = vec![<$number>::default(); len / size];
            read(as_bytes_mut(&mut out))?;
            ps.write(PsArray(out))
        }};
    }
    match numbers {
        NumberType::Byte => write_as!(u8),
        NumberType::SByte => write_as!(i8),
        NumberType::Int16 => write_as!(i16),
        NumberType::UInt16 => write_as!(u16),
        NumberType::Int32 => write_as!(i32),
        NumberType::UInt32 => write_as!(u32),
        NumberType::Int64 => write_as!(i64),
        NumberType::UInt64 => write_as!(u64),
        NumberType::Single => write_as!(f32),
        NumberType::Double => write_as!(f64),
    }
}
