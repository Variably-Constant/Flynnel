//! The declared kernels' descriptions under `flynnel.kernels`: what each
//! kernel takes and returns, as the module's cmdlet for it declares its
//! parameters, and the revision of the kernels' results.
//!
//! `DESCRIPTORS` contains one `KernelDescriptor` per kernel in this build,
//! in the module's order, and `descriptor_for` finds one by the kernel's
//! name or its cmdlet's. `REVISION` rises whenever a change can change what
//! some kernel returns, so two builds that report the same revision return
//! the same results.

use pyo3::prelude::*;
use pyo3::types::{PyModule, PyTuple};

use flynnel::kernels;

use crate::types::mirror_enum;

mirror_enum! {
    /// What a kernel takes as its input.
    InputKind mirrors flynnel::kernels::InputKind in "flynnel.kernels" at "kernels" {
        /// One array of doubles, which the kernel works on as its own copy.
        Doubles,
        /// One typed double array, changed in place.
        DoublesInPlace,
        /// Two arrays of doubles of one length.
        TwoDoubles,
        /// A list of file paths.
        Paths,
        /// A list of file paths and a list of expected roots of the same
        /// length.
        PathsAndManifest,
        /// One string.
        Text,
    }
}

mirror_enum! {
    /// What a kernel returns, as the module's cmdlet returns it.
    AnswerKind mirrors flynnel::kernels::AnswerKind in "flynnel.kernels" at "kernels" {
        /// An array of doubles.
        Doubles,
        /// Nothing: the input array was changed in place.
        Nothing,
        /// One double.
        Double,
        /// One Flynnel.Reduction.
        Reduction,
        /// A Flynnel.HistogramBin row per bin, or one Flynnel.Histogram when
        /// asked for the whole.
        Histogram,
        /// A Flynnel.FileHash row per readable file.
        FileHashes,
        /// A Flynnel.HashCheck row per file.
        HashChecks,
        /// A Flynnel.FileMatch row per matching line.
        FileMatches,
        /// A Flynnel.FileMeasure row per readable file.
        FileMeasures,
        /// A Flynnel.TextMatch row per match.
        TextMatches,
        /// One Flynnel.TextMeasure.
        TextMeasure,
        /// An array of strings.
        Strings,
        /// One string.
        Text,
    }
}

/// A parameter's type, as the module's cmdlet declares it.
#[pyclass(module = "flynnel.kernels", frozen)]
pub struct ParamType {
    inner: kernels::ParamType,
}

#[pymethods]
impl ParamType {
    /// Which type: Doubles, Double, Count, Switch, Text, Texts, Object,
    /// Plan, or Choice for one name out of a fixed set.
    #[getter]
    fn kind(&self) -> &'static str {
        match self.inner {
            kernels::ParamType::Doubles => "Doubles",
            kernels::ParamType::Double => "Double",
            kernels::ParamType::Count => "Count",
            kernels::ParamType::Switch => "Switch",
            kernels::ParamType::Text => "Text",
            kernels::ParamType::Texts => "Texts",
            kernels::ParamType::Object => "Object",
            kernels::ParamType::Plan => "Plan",
            kernels::ParamType::Choice { .. } => "Choice",
        }
    }

    /// Every name a Choice takes, in declaration order; empty for every
    /// other kind.
    #[getter]
    fn names(&self) -> Vec<&'static str> {
        match self.inner {
            kernels::ParamType::Choice { names, .. } => names.to_vec(),
            kernels::ParamType::Doubles
            | kernels::ParamType::Double
            | kernels::ParamType::Count
            | kernels::ParamType::Switch
            | kernels::ParamType::Text
            | kernels::ParamType::Texts
            | kernels::ParamType::Object
            | kernels::ParamType::Plan => Vec::new(),
        }
    }

    /// The CLR type the module's cmdlet declares for it.
    fn clr(&self) -> &'static str {
        self.inner.clr()
    }
}

/// One parameter of a kernel's cmdlet.
#[pyclass(module = "flynnel.kernels", frozen)]
pub struct ParamDescriptor {
    inner: kernels::ParamDescriptor,
}

const _: () = crate::fits_python::<ParamType>();
const _: () = crate::fits_python::<ParamDescriptor>();

#[pymethods]
impl ParamDescriptor {
    /// The parameter's name as PowerShell spells it.
    #[getter]
    fn name(&self) -> &'static str {
        self.inner.name
    }

    /// Its type.
    #[getter]
    fn ty(&self) -> ParamType {
        ParamType {
            inner: self.inner.ty,
        }
    }

    /// Whether the cmdlet requires it.
    #[getter]
    fn mandatory(&self) -> bool {
        self.inner.mandatory
    }

    /// Its position, when it binds by position; None otherwise.
    #[getter]
    fn position(&self) -> Option<u32> {
        self.inner.position
    }

    /// Whether it takes pipeline input.
    #[getter(from_pipeline)]
    fn takes_pipeline(&self) -> bool {
        self.inner.from_pipeline
    }
}

/// One declared kernel: its name, the module's cmdlet that runs it, and
/// what it takes and returns.
#[pyclass(module = "flynnel.kernels", frozen)]
pub struct KernelDescriptor {
    inner: &'static kernels::KernelDescriptor,
}

#[pymethods]
impl KernelDescriptor {
    /// The kernel's name.
    #[getter]
    fn kernel(&self) -> &'static str {
        self.inner.kernel
    }

    /// The module's cmdlet for it.
    #[getter]
    fn cmdlet(&self) -> &'static str {
        self.inner.cmdlet
    }

    /// What it takes.
    #[getter]
    fn input(&self) -> InputKind {
        self.inner.input.into()
    }

    /// What it returns.
    #[getter]
    fn answer(&self) -> AnswerKind {
        self.inner.answer.into()
    }

    /// The cmdlet's parameters, in the order it declares them.
    #[getter]
    fn params(&self) -> Vec<ParamDescriptor> {
        self.inner
            .params
            .iter()
            .map(|p| ParamDescriptor { inner: *p })
            .collect()
    }
}

/// The descriptor of the kernel named `kernel`, or of the kernel whose
/// cmdlet is named `kernel`, compared without regard to ASCII case; None
/// for a name no kernel or cmdlet has.
#[pyfunction]
fn descriptor_for(kernel: &str) -> Option<KernelDescriptor> {
    kernels::descriptor_for(kernel).map(|inner| KernelDescriptor { inner })
}

/// Adds the descriptions to `flynnel.kernels`.
pub(super) fn register(root: &Bound<'_, PyModule>) -> PyResult<()> {
    crate::module_at(root, InputKind::AT)?.add_class::<InputKind>()?;
    crate::module_at(root, AnswerKind::AT)?.add_class::<AnswerKind>()?;
    let at = crate::module_at(root, "kernels")?;
    at.add_class::<ParamType>()?;
    at.add_class::<ParamDescriptor>()?;
    at.add_class::<KernelDescriptor>()?;
    at.add_function(wrap_pyfunction!(descriptor_for, &at)?)?;
    let described = PyTuple::new(
        root.py(),
        kernels::DESCRIPTORS
            .iter()
            .map(|inner| KernelDescriptor { inner }),
    )?;
    at.add("DESCRIPTORS", described)?;
    at.add("REVISION", kernels::REVISION)?;
    Ok(())
}
