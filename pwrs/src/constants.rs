//! The crate's format and tuning constants and its embedded kernel text,
//! readable by name.

use pwrs::prelude::*;

use crate::wildcard::{Pattern, a_wildcard_pattern, has_wildcards};

/// One of the crate's constants.
#[psclass(name = "Flynnel.Constant")]
#[derive(Clone, Default)]
pub struct Constant {
    /// Its name in the crate.
    pub name: String,
    /// The crate module that declares it.
    pub module: String,
    /// Its value, for a number. Null for text.
    pub value: Option<u64>,
    /// Its text, for kernel source or PTX the crate embeds. Null for a
    /// number.
    pub text: Option<String>,
}

fn number(module: &str, name: &str, value: u64) -> Constant {
    Constant { name: name.to_string(), module: module.to_string(), value: Some(value), text: None }
}

fn text(module: &str, name: &str, value: &str) -> Constant {
    Constant { name: name.to_string(), module: module.to_string(), value: None, text: Some(value.to_string()) }
}

/// Every constant this cmdlet answers, in module order.
fn constants() -> Vec<Constant> {
    use flynnel::gpu_peer::linalg;
    use flynnel::sched::calibration_store as store;
    const STORE: &str = "flynnel::sched::calibration_store";
    const LINALG: &str = "flynnel::gpu_peer::linalg";
    vec![
        number("flynnel::backend::accel_op", "LAUNCH_AMORTIZATION_FACTOR", flynnel::backend::accel_op::LAUNCH_AMORTIZATION_FACTOR),
        number(LINALG, "TANDEM_CPU_CHUNK", linalg::TANDEM_CPU_CHUNK as u64),
        text(LINALG, "LINALG_PTX", linalg::LINALG_PTX),
        text(LINALG, "LINALG_CU", linalg::LINALG_CU),
        text(LINALG, "LINALG_BISECT_PTX", linalg::LINALG_BISECT_PTX),
        text(LINALG, "LINALG_BISECT_CU", linalg::LINALG_BISECT_CU),
        text(LINALG, "LINALG_LU_PTX", linalg::LINALG_LU_PTX),
        text(LINALG, "LINALG_LU_CU", linalg::LINALG_LU_CU),
        number("flynnel::sched::adaptive_profile", "AUTO_MIGRATION_HYSTERESIS", u64::from(flynnel::sched::adaptive_profile::AUTO_MIGRATION_HYSTERESIS)),
        number(STORE, "CALIBRATION_MAGIC", store::CALIBRATION_MAGIC),
        number(STORE, "LAYOUT_VERSION", u64::from(store::LAYOUT_VERSION)),
        number(STORE, "MAX_ACCEL", store::MAX_ACCEL as u64),
        number(STORE, "LEASE_STALE_NS", store::LEASE_STALE_NS),
        number(STORE, "NO_WRITER", u64::from(store::NO_WRITER)),
        number(STORE, "PROVISIONAL_SPREAD_PER_MILLE", u64::from(store::PROVISIONAL_SPREAD_PER_MILLE)),
        number(STORE, "OCCUPANCY_UNRECORDED", u64::from(store::OCCUPANCY_UNRECORDED)),
        number(STORE, "ACCEL_DOORBELL_OK", u64::from(store::ACCEL_DOORBELL_OK)),
        number("flynnel::sched::par_iter", "DEFAULT_CALIBRATION_MAX_AGE_S", flynnel::sched::par_iter::DEFAULT_CALIBRATION_MAX_AGE_S),
        number("flynnel::sched::split_observer", "AUTO_CLASSIFY_QUANTUM", flynnel::sched::split_observer::AUTO_CLASSIFY_QUANTUM),
    ]
}

/// Reads the crate's format and tuning constants and the kernel text it
/// embeds, by their names in the crate.
///
/// A number's value is in Value and a text's in Text. -Name takes wildcards;
/// a name with no wildcard that matches no constant is refused.
///
/// # Examples
///
/// `Get-FlynnelConstant`
///
/// `Get-FlynnelConstant -Name LAYOUT_VERSION`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Get",
    noun = "FlynnelConstant",
    alias = "Get-FlyConstant",
    supports_paging,
    output = ["Flynnel.Constant"]
)]
#[derive(Default)]
pub struct GetFlynnelConstant {
    /// Only constants with this name, which takes wildcards.
    #[param(position = 0, value_from_pipeline, validate_with = a_wildcard_pattern)]
    pub name: Option<String>,
}

impl Cmdlet for GetFlynnelConstant {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let mut rows = constants();
        if let Some(name) = &self.name {
            let pattern = Pattern::new(name)?;
            let mut kept = Vec::with_capacity(rows.len());
            for row in rows {
                if pattern.matches(&row.name)? {
                    kept.push(row);
                }
            }
            if kept.is_empty() && !has_wildcards(name)? {
                return Err(PsError::new(
                    ErrorCategory::ObjectNotFound,
                    "FlynnelNoConstant",
                    format!("Get-FlynnelConstant answers no constant named '{name}'"),
                )
                .terminating());
            }
            rows = kept;
        }
        crate::paging::write_paged(ps, rows)
    }
}
