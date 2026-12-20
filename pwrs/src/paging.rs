//! Paging for the listing cmdlets: the rows a call answers, written
//! within the caller's -Skip and -First, after the total count when
//! -IncludeTotalCount asks for it.

use pwrs::prelude::*;

/// Writes `rows` within the caller's -Skip and -First, and first the
/// total count of `rows` when -IncludeTotalCount is given. The count is
/// exact: every listing here holds all of its rows before it writes one.
pub(crate) fn write_paged<T: IntoPs>(ps: &Pipeline<'_>, rows: Vec<T>) -> PsResult<()> {
    let paging = ps.paging()?;
    let total = rows.len() as u64;
    if paging.include_total_count {
        ps.write_total_count(total, 1.0)?;
    }
    let window = paging.window(total);
    let skip = window.start as usize;
    let take = (window.end - window.start) as usize;
    for row in rows.into_iter().skip(skip).take(take) {
        ps.write(row)?;
    }
    Ok(())
}
