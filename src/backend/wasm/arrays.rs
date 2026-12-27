//! Arrays of WebAssembly's numbers, for a program that finds out the types
//! of a function only while it runs.

use super::{WasmBackend, WasmReturn, WasmType};
use crate::backend::{BackendError, KernelArg, KernelHandle, Number};
use crate::sched::call_site::site_for_key;
use crate::sched::plan::JobPlan;

/// Numbers of one of WebAssembly's types.
///
/// [`WasmBackend::call_arrays`] takes and returns them. They are for a
/// program that finds out the types of a function only while it runs, such
/// as a binding for another language. Rust code that knows the types uses
/// [`WasmBackend::call_many`].
#[derive(Clone, Debug, PartialEq)]
pub enum WasmArray {
    /// 32-bit integers.
    I32(Vec<i32>),
    /// 64-bit integers.
    I64(Vec<i64>),
    /// 32-bit floats.
    F32(Vec<f32>),
    /// 64-bit floats.
    F64(Vec<f64>),
}

impl WasmArray {
    /// `numbers` as numbers of the type `ty`.
    ///
    /// WebAssembly has one integer type for signed and unsigned numbers, so
    /// a whole number fits [`WasmType::I32`] when an `i32` or a `u32` can
    /// hold it, and [`WasmType::I64`] when an `i64` or a `u64` can. A float
    /// type takes every number and rounds it to the nearest one it has.
    ///
    /// # Errors
    ///
    /// A [`BackendError::Launch`] that names the first number that an
    /// integer type cannot hold: one that is too large or too small, or one
    /// with a fraction.
    pub fn from_numbers<T: Number>(ty: WasmType, numbers: &[T]) -> Result<Self, BackendError> {
        fn whole<T: Number, N>(
            numbers: &[T],
            name: &str,
            fit: impl Fn(i128) -> Option<N>,
        ) -> Result<Vec<N>, BackendError> {
            let mut fitted = Vec::with_capacity(numbers.len());
            for (position, number) in numbers.iter().enumerate() {
                match number.wasm_whole().and_then(&fit) {
                    Some(number) => fitted.push(number),
                    None => {
                        let place = match numbers.len() {
                            1 => String::new(),
                            _ => format!(", the number at position {position},"),
                        };
                        return Err(BackendError::Launch(format!(
                            "{number}{place} does not fit into an {name}"
                        )));
                    }
                }
            }
            Ok(fitted)
        }
        Ok(match ty {
            WasmType::I32 => Self::I32(whole(numbers, "i32", |number| {
                let fits = (i128::from(i32::MIN)..=i128::from(u32::MAX)).contains(&number);
                fits.then_some(number as i32)
            })?),
            WasmType::I64 => Self::I64(whole(numbers, "i64", |number| {
                let fits = (i128::from(i64::MIN)..=i128::from(u64::MAX)).contains(&number);
                fits.then_some(number as i64)
            })?),
            WasmType::F32 => Self::F32(numbers.iter().map(|number| number.wasm_single()).collect()),
            WasmType::F64 => Self::F64(numbers.iter().map(|number| number.wasm_double()).collect()),
        })
    }

    /// How many numbers there are.
    pub fn len(&self) -> usize {
        match self {
            Self::I32(numbers) => numbers.len(),
            Self::I64(numbers) => numbers.len(),
            Self::F32(numbers) => numbers.len(),
            Self::F64(numbers) => numbers.len(),
        }
    }

    /// Whether there are no numbers.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The argument of the call `call`: the number at that position, or the
    /// only number of an array with one.
    fn argument(&self, call: usize) -> KernelArg<'static> {
        let at = if self.len() == 1 { 0 } else { call };
        match self {
            Self::I32(numbers) => KernelArg::I32(numbers[at]),
            Self::I64(numbers) => KernelArg::I64(numbers[at]),
            Self::F32(numbers) => KernelArg::F32(numbers[at]),
            Self::F64(numbers) => KernelArg::F64(numbers[at]),
        }
    }
}

impl WasmBackend {
    /// Call the kernel's function for each number of `arguments` on the
    /// workers, and return the results as one array.
    ///
    /// `arguments` has one array for each parameter of the function. The
    /// first call takes the first number of each array, the second call the
    /// second number, and so on. All arrays have the same length, except
    /// that an array with one number gives that number to every call.
    /// [`Self::signature`] gives the types that the arrays need.
    ///
    /// The calls run as [`Self::call_many`] describes. Their time is
    /// measured separately for each kernel, unless the plan names a site.
    ///
    /// # Errors
    ///
    /// As [`Self::call_many`], and a [`BackendError::Launch`] for arrays of
    /// different lengths and for a function that does not return exactly
    /// one number.
    ///
    /// # Example
    ///
    /// ```no_run
    /// use flynnel::backend::wasm::{WasmArray, WasmBackend, WasmType};
    /// use flynnel::{BackendError, DispatchBackend, JobPlan};
    ///
    /// // A module whose `add` returns the sum of two i32 numbers.
    /// fn add_ten(module: &[u8], numbers: &[i16]) -> Result<WasmArray, BackendError> {
    ///     let wasm = WasmBackend::new()?;
    ///     let add = wasm.register_kernel("add", module)?;
    ///     let plan = JobPlan::new(0, numbers.len() as u32);
    ///     let left = WasmArray::from_numbers(WasmType::I32, numbers)?;
    ///     wasm.call_arrays(&plan, add, &[left, WasmArray::I32(vec![10])])
    /// }
    /// ```
    pub fn call_arrays(
        &self,
        plan: &JobPlan,
        handle: KernelHandle,
        arguments: &[WasmArray],
    ) -> Result<WasmArray, BackendError> {
        let refuse = |why: String| Err(BackendError::Launch(why));
        let result = match self.signature(handle)?.results[..] {
            [result] => result,
            ref results => {
                return refuse(format!(
                    "the wasm function returns {}, and a call with arrays needs one number",
                    WasmType::list(results)
                ));
            }
        };
        let mut calls = 1;
        for length in arguments.iter().map(WasmArray::len).filter(|&length| length != 1) {
            if calls != 1 && calls != length {
                return refuse(format!(
                    "the arrays have different lengths, {calls} and {length} among them"
                ));
            }
            calls = length;
        }
        let plan = plan.with_site_if_none(site_for_key(self.site_key(handle)));
        let run = Calls { wasm: self, plan: &plan, handle, count: calls, result };
        match arguments {
            [a] => run.with(|call| [a.argument(call)]),
            [a, b] => run.with(|call| [a.argument(call), b.argument(call)]),
            [a, b, c] => run.with(|call| [a.argument(call), b.argument(call), c.argument(call)]),
            _ => run.with(|call| {
                arguments.iter().map(|array| array.argument(call)).collect::<Vec<_>>()
            }),
        }
    }
}

/// The calls of one [`WasmBackend::call_arrays`].
struct Calls<'a> {
    wasm: &'a WasmBackend,
    plan: &'a JobPlan,
    handle: KernelHandle,
    count: usize,
    /// The type that the function returns.
    result: WasmType,
}

impl Calls<'_> {
    /// Make the calls with the arguments that `args` gives each of them.
    fn with<A: AsRef<[KernelArg<'static>]>>(
        &self,
        args: impl Fn(usize) -> A + Sync,
    ) -> Result<WasmArray, BackendError> {
        match self.result {
            WasmType::I32 => self.returning(args).map(WasmArray::I32),
            WasmType::I64 => self.returning(args).map(WasmArray::I64),
            WasmType::F32 => self.returning(args).map(WasmArray::F32),
            WasmType::F64 => self.returning(args).map(WasmArray::F64),
        }
    }

    fn returning<A: AsRef<[KernelArg<'static>]>, R: WasmReturn + Send>(
        &self,
        args: impl Fn(usize) -> A + Sync,
    ) -> Result<Vec<R>, BackendError> {
        self.wasm.call_many(self.plan, self.handle, self.count, args)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_become_numbers_of_the_type_asked_for() {
        let from_i64 = |ty| WasmArray::from_numbers(ty, &[-1_i64, 0, 4_294_967_295]);
        assert_eq!(from_i64(WasmType::I32).expect("they fit"), WasmArray::I32(vec![-1, 0, -1]));
        let expected = WasmArray::I64(vec![-1, 0, 4_294_967_295]);
        assert_eq!(from_i64(WasmType::I64).expect("they fit"), expected);
        let expected = WasmArray::F64(vec![-1.0, 0.0, 4_294_967_295.0]);
        assert_eq!(from_i64(WasmType::F64).expect("they fit"), expected);

        let from_f64 = |ty| WasmArray::from_numbers(ty, &[3.0_f64, -2.0]);
        assert_eq!(from_f64(WasmType::I32).expect("they fit"), WasmArray::I32(vec![3, -2]));
        assert_eq!(from_f64(WasmType::F32).expect("they fit"), WasmArray::F32(vec![3.0, -2.0]));
        let bytes = WasmArray::from_numbers(WasmType::I64, &[7_u8, 255]).expect("they fit");
        assert_eq!(bytes, WasmArray::I64(vec![7, 255]));
        let largest = WasmArray::from_numbers(WasmType::I64, &[u64::MAX]).expect("it fits");
        assert_eq!(largest, WasmArray::I64(vec![-1]));
    }

    #[test]
    fn a_number_that_an_integer_type_cannot_hold_is_refused_with_its_position() {
        let refused = |result: Result<WasmArray, BackendError>| match result {
            Err(BackendError::Launch(why)) => why,
            other => panic!("a number that does not fit gave {other:?}"),
        };
        let why = refused(WasmArray::from_numbers(WasmType::I32, &[1.0_f64, 2.5]));
        assert_eq!(why, "2.5, the number at position 1, does not fit into an i32");
        let why = refused(WasmArray::from_numbers(WasmType::I64, &[-0.5_f64]));
        assert_eq!(why, "-0.5 does not fit into an i64");
        for number in [f64::NAN, f64::INFINITY, 1e300, 18_446_744_073_709_551_616.0] {
            refused(WasmArray::from_numbers(WasmType::I64, &[number]));
        }
        refused(WasmArray::from_numbers(WasmType::I32, &[4_294_967_296_i64]));
        refused(WasmArray::from_numbers(WasmType::I32, &[-2_147_483_649_i64]));
    }
}
