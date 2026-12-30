//! The text kernels under `flynnel.kernels`, over one large str: the
//! literal search, the counts, the split and the rewrite, run on the pool
//! with the GIL released.
//!
//! A str is read in place, as the UTF-8 the interpreter stores for it,
//! since a str cannot change while a kernel reads it. A str with no UTF-8
//! form, one that contains a lone surrogate, raises UnicodeEncodeError
//! before any work.
//! A match's index counts code points, so `text[m.index:]` starts at the
//! match, and its byte_index is the crate's UTF-8 byte offset.

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyModule;

use flynnel::kernels;

use super::{jobs, kernel_plan, refusal_err, run_on_pool};
use crate::plan::Plan;
use crate::types::mirror_enum;

mirror_enum! {
    /// What update_text does to the text.
    TextTransform mirrors flynnel::kernels::TextTransform in "flynnel.kernels" at "kernels" {
        /// Replace every non-overlapping occurrence of the pattern with the
        /// replacement.
        Replace,
        /// Upper-case, by the Unicode mapping.
        ToUpper,
        /// Lower-case, by the Unicode mapping.
        ToLower,
    }
}

/// A place in a str where a pattern was found.
#[pyclass(module = "flynnel.kernels", frozen)]
pub struct TextMatch {
    /// The match's position in code points, counting from zero, so
    /// `text[index:]` starts at the match.
    #[pyo3(get)]
    index: u64,
    /// The match's UTF-8 byte offset, counting from zero, which is the
    /// position the crate and the module report.
    #[pyo3(get)]
    byte_index: u64,
    /// The line the match is on, counting from one.
    #[pyo3(get)]
    line_number: u64,
    /// The whole line the match is on, without its terminator.
    #[pyo3(get)]
    line: String,
}

/// What a text measurement returns.
#[pyclass(module = "flynnel.kernels", frozen)]
pub struct TextMeasure {
    /// How many bytes the text has in UTF-8.
    #[pyo3(get)]
    bytes: u64,
    /// How many lines it has. A final line with no terminator counts.
    #[pyo3(get)]
    lines: u64,
    /// How many words it has, a word being a run of bytes that are not
    /// ASCII whitespace.
    #[pyo3(get)]
    words: u64,
    /// How many times the pattern occurs, counting non-overlapping
    /// occurrences as str.count does. None when no pattern was given.
    #[pyo3(get)]
    matches: Option<u64>,
}

/// Each match's position in code points, from its UTF-8 byte offset. The
/// offsets arrive ascending, so one walk over the text up to the last
/// match converts them all.
fn code_point_positions(text: &str, found: &[kernels::TextMatch]) -> PyResult<Vec<u64>> {
    let mut positions = Vec::with_capacity(found.len());
    let mut at = 0usize;
    let mut points = 0u64;
    for m in found {
        let to = usize::try_from(m.index).map_err(|overflow| {
            PyRuntimeError::new_err(format!(
                "a match at byte {} is beyond what this host can address: {overflow}",
                m.index
            ))
        })?;
        let Some(span) = text.get(at..to) else {
            return Err(PyRuntimeError::new_err(format!(
                "a match at byte {to} does not follow the one before it on a character \
                 boundary; this is a defect in the kernel, not in the input"
            )));
        };
        points += span.chars().count() as u64;
        at = to;
        positions.push(points);
    }
    Ok(positions)
}

/// Every occurrence of the literal `pattern` in `text`, each with its line,
/// in ascending order. Every position the pattern starts at is a match, so
/// occurrences may overlap.
#[pyfunction]
#[pyo3(signature = (text, pattern, *, plan=None))]
fn search_text<'py>(
    py: Python<'py>,
    text: &str,
    pattern: &str,
    plan: Option<PyRef<'py, Plan>>,
) -> PyResult<Vec<TextMatch>> {
    let plan = kernel_plan(plan.as_deref(), text.len())?;
    let (found, positions) = py.detach(|| -> PyResult<_> {
        let job = kernels::search_text(text, pattern).map_err(refusal_err)?;
        let found = run_on_pool(&plan, job, text.len())?;
        let positions = code_point_positions(text, &found)?;
        Ok((found, positions))
    })?;
    Ok(found
        .into_iter()
        .zip(positions)
        .map(|(m, index)| TextMatch {
            index,
            byte_index: m.index,
            line_number: m.line_number,
            line: m.line,
        })
        .collect())
}

/// The bytes, lines and words of `text`, and the non-overlapping
/// occurrences of `pattern` when one is given.
#[pyfunction]
#[pyo3(signature = (text, *, pattern=None, plan=None))]
fn text_count<'py>(
    py: Python<'py>,
    text: &str,
    pattern: Option<&str>,
    plan: Option<PyRef<'py, Plan>>,
) -> PyResult<TextMeasure> {
    let plan = kernel_plan(plan.as_deref(), text.len())?;
    let m = py.detach(|| -> PyResult<_> {
        let job = kernels::text_count(text, pattern).map_err(refusal_err)?;
        run_on_pool(&plan, job, text.len())
    })?;
    Ok(TextMeasure {
        bytes: m.bytes,
        lines: m.lines,
        words: m.words,
        matches: m.matches,
    })
}

/// `text` split on every non-overlapping occurrence of the literal
/// `separator`, left to right, as str.split does; `no_empty` drops the
/// empty pieces two adjacent separators make.
#[pyfunction]
#[pyo3(signature = (text, separator, *, no_empty=false, plan=None))]
fn split_text<'py>(
    py: Python<'py>,
    text: &str,
    separator: &str,
    no_empty: bool,
    plan: Option<PyRef<'py, Plan>>,
) -> PyResult<Vec<String>> {
    let plan = kernel_plan(plan.as_deref(), text.len())?;
    py.detach(|| {
        let job = kernels::split_text(text, separator, no_empty).map_err(refusal_err)?;
        run_on_pool(&plan, job, text.len())
    })
}

/// `text` rewritten by `op`. Replace swaps every non-overlapping occurrence
/// of `pattern` for `replacement`, and leaving the replacement out deletes
/// the pattern. ToUpper and ToLower map case by the Unicode mapping, piece
/// by piece, with ToLower's pieces ending only after ASCII whitespace, so a
/// capital sigma lowers by the letters on both sides of it.
#[pyfunction]
#[pyo3(signature = (text, op, *, pattern=None, replacement=None, plan=None))]
fn update_text<'py>(
    py: Python<'py>,
    text: &str,
    op: TextTransform,
    pattern: Option<&str>,
    replacement: Option<&str>,
    plan: Option<PyRef<'py, Plan>>,
) -> PyResult<String> {
    let plan = kernel_plan(plan.as_deref(), text.len())?;
    py.detach(|| {
        let job =
            kernels::update_text(text, op.into(), pattern, replacement).map_err(refusal_err)?;
        run_on_pool(&plan, job, text.len())
    })
}

// ---------------------------------------------------------------------
// The text kernels' jobs
// ---------------------------------------------------------------------

/// The job behind `search_text`, which returns its list of TextMatch. The
/// job owns a copy of the text.
#[pyfunction]
fn search_text_job(text: &str, pattern: &str) -> PyResult<jobs::Job> {
    let owned = jobs::Owned::new(
        text.to_string(),
        |text| kernels::search_text(text, pattern),
        |py, found, text| {
            let positions = py.detach(|| code_point_positions(text, &found))?;
            let matches: Vec<TextMatch> = found
                .into_iter()
                .zip(positions)
                .map(|(m, index)| TextMatch {
                    index,
                    byte_index: m.index,
                    line_number: m.line_number,
                    line: m.line,
                })
                .collect();
            Ok(matches.into_pyobject(py)?.into_any().unbind())
        },
    )
    .map_err(refusal_err)?;
    Ok(jobs::Job::new("search_text", owned))
}

/// The job behind `text_count`, which returns its TextMeasure. The job
/// owns a copy of the text.
#[pyfunction]
#[pyo3(signature = (text, *, pattern=None))]
fn text_count_job(text: &str, pattern: Option<&str>) -> PyResult<jobs::Job> {
    let owned = jobs::Owned::new(
        text.to_string(),
        |text| kernels::text_count(text, pattern),
        |py, m, _text| {
            let measure = TextMeasure {
                bytes: m.bytes,
                lines: m.lines,
                words: m.words,
                matches: m.matches,
            };
            Ok(Py::new(py, measure)?.into_any())
        },
    )
    .map_err(refusal_err)?;
    Ok(jobs::Job::new("text_count", owned))
}

/// The job behind `split_text`, which returns its list of pieces. The job
/// owns a copy of the text.
#[pyfunction]
#[pyo3(signature = (text, separator, *, no_empty=false))]
fn split_text_job(text: &str, separator: &str, no_empty: bool) -> PyResult<jobs::Job> {
    let owned = jobs::Owned::new(
        text.to_string(),
        |text| kernels::split_text(text, separator, no_empty),
        |py, pieces, _text| Ok(pieces.into_pyobject(py)?.into_any().unbind()),
    )
    .map_err(refusal_err)?;
    Ok(jobs::Job::new("split_text", owned))
}

/// The job behind `update_text`, which returns the rewritten str. The job
/// owns a copy of the text.
#[pyfunction]
#[pyo3(signature = (text, op, *, pattern=None, replacement=None))]
fn update_text_job(
    text: &str,
    op: TextTransform,
    pattern: Option<&str>,
    replacement: Option<&str>,
) -> PyResult<jobs::Job> {
    let owned = jobs::Owned::new(
        text.to_string(),
        |text| kernels::update_text(text, op.into(), pattern, replacement),
        |py, rewritten, _text| Ok(rewritten.into_pyobject(py)?.into_any().unbind()),
    )
    .map_err(refusal_err)?;
    Ok(jobs::Job::new("update_text", owned))
}

/// Adds the text kernels to `flynnel.kernels`.
pub(super) fn register(root: &Bound<'_, PyModule>) -> PyResult<()> {
    crate::module_at(root, TextTransform::AT)?.add_class::<TextTransform>()?;
    let at = crate::module_at(root, "kernels")?;
    at.add_class::<TextMatch>()?;
    at.add_class::<TextMeasure>()?;
    at.add_function(wrap_pyfunction!(search_text, &at)?)?;
    at.add_function(wrap_pyfunction!(text_count, &at)?)?;
    at.add_function(wrap_pyfunction!(split_text, &at)?)?;
    at.add_function(wrap_pyfunction!(update_text, &at)?)?;
    at.add_function(wrap_pyfunction!(search_text_job, &at)?)?;
    at.add_function(wrap_pyfunction!(text_count_job, &at)?)?;
    at.add_function(wrap_pyfunction!(split_text_job, &at)?)?;
    at.add_function(wrap_pyfunction!(update_text_job, &at)?)?;
    Ok(())
}
