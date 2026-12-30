//! The `Flynnel:` drive: a running scheduler, browsed.
//!
//! # Read only, and that is a decision rather than an omission
//!
//! There is no `New-Item`, no `Remove-Item`, no `Set-Content`. A drive
//! that could change the scheduler would be a second way to do what
//! the Set- cmdlets already do, and two ways to write one setting is
//! how they drift apart. The binding framework's own defaults refuse
//! every write with a clear error, so the refusal is what this
//! provider gets by not implementing them. `Get-ItemProperty` reads the
//! properties of an item's object; `Set-ItemProperty` and the other
//! cmdlets that change a property are writes and are refused the same
//! way.
//!
//! # Every leaf is the object a cmdlet writes
//!
//! Not a second rendering of it. `Flynnel:\host\cpu` returns the same
//! `Flynnel.CpuInfo` that `Get-FlynnelCpuInfo` writes, built by the
//! same function. Two renderings of one reading drift, and a script
//! comparing a drive against a cmdlet would be comparing this module
//! against itself. The suite asserts the equality field by field,
//! which is the check that keeps them together.
//!
//! One consequence a caller meets immediately: a leaf has no `Name`.
//! A `Flynnel.CpuInfo` has no such property, and adding one here
//! would make the drive's object differ from the cmdlet's, which is
//! the single thing this design must not do. `PSChildName` is the
//! name, supplied by the engine from the item's path, and it is what
//! `Get-ChildItem | ForEach-Object { $_.PSChildName }` reads.
//! Containers do have `Name`, because their object is this
//! provider's own and has nothing to stay equal to.
//!
//! # A level that cannot be read reports it
//!
//! A container that exists and is empty is a different result from a
//! path that is not there, and a script cannot tell them apart if the
//! second is used for the first. So a reading this host cannot take -
//! the latency table on a machine whose ping-pong sweep could not pin
//! threads, or the calibration store where no calibration directory is
//! configured - is a leaf that exists and contains nothing.

use pwrs::prelude::*;

/// The drive's tree, which is fixed: the scheduler's shape does not
/// change, only its readings do.
///
/// Stored as a path list rather than built per call so enumerating a
/// container is one pass over this table, and so a path that is not
/// here is not there.
const CONTAINERS: [&str; 9] = [
    "host",
    "pool",
    "pool/workers",
    "sites",
    "backends",
    "backends/accel-ops",
    "calibration",
    "trace",
    "peer",
];

/// Every leaf whose path is fixed, by its normalized path.
///
/// `pool/workers` has children too, but how many is a reading rather
/// than a shape, so they are not here; [`FlynnelDrive::children_of`]
/// reads them from the pool.
const LEAVES: [&str; 12] = [
    "host/topology",
    "host/cpu",
    "host/latency",
    "host/cache",
    "pool/summary",
    "pool/spin",
    "pool/split",
    "calibration/summary",
    "calibration/thresholds",
    "calibration/store",
    "trace/enabled",
    "trace/events",
];

/// A provider path in internal form: forward slashes, no leading or
/// trailing separator, and the root is the empty string.
fn norm(path: &str) -> String {
    path.replace('\\', "/").trim_matches('/').to_string()
}

/// The container a path is in, or the empty root.
fn parent_of(path: &str) -> &str {
    match path.rfind('/') {
        Some(i) => &path[..i],
        None => "",
    }
}

/// A browsable view of the running scheduler.
///
/// One instance per drive. It stores nothing: every reading is taken
/// from the scheduler when a command requests it, because a drive that
/// cached a reading would show a pool that has since been started or a
/// calibration that has since been taken.
#[provider(name = "Flynnel")]
#[derive(Default)]
pub struct FlynnelDrive {}

impl FlynnelDrive {
    /// The object at one leaf, or None where the host cannot take that
    /// reading.
    fn leaf_value(path: &str) -> PsResult<Option<PsObject>> {
        // The levels whose children are readings have their key in
        // the name, so they are matched before the fixed paths.
        if let Some(name) = path.strip_prefix("pool/workers/") {
            return match Self::worker_by_name(name) {
                Some(w) => Ok(Some(w.into_ps()?)),
                None => Ok(None),
            };
        }
        if let Some(name) = path.strip_prefix("sites/") {
            // Matched by name within each reading of the registry, so a
            // site registered between two readings cannot pair one site's
            // name with another's row.
            if let Some(e) = flynnel::registered_sites()
                .iter()
                .find(|e| Self::located_site_name(e) == name)
            {
                return Ok(Some(crate::observe::call_site_row(e).into_ps()?));
            }
            if let Some(e) = flynnel::registered_keyed_sites()
                .iter()
                .find(|e| Self::keyed_site_name(e) == name)
            {
                return Ok(Some(crate::observe::keyed_site_row(e).into_ps()?));
            }
            return Ok(None);
        }
        // A wave is named by the id its row has, matched against the
        // rows of this reading rather than parsed, so "05" finds nothing.
        if let Some(id) = path.strip_prefix("peer/waves/") {
            // With no peer running there is no wave of any id.
            let Some(rows) = crate::gpupeer::running_wave_rows() else {
                return Ok(None);
            };
            return match rows.into_iter().find(|w| w.id.to_string() == id) {
                Some(row) => Ok(Some(row.into_ps()?)),
                None => Ok(None),
            };
        }
        // Before the backend kinds, because every path under
        // `backends\accel-ops` also begins with `backends/`.
        if let Some(name) = path.strip_prefix("backends/accel-ops/") {
            return match crate::backends::accel_op_rows()
                .into_iter()
                .find(|r| Self::accel_op_name(&r.name) == name)
            {
                Some(row) => Ok(Some(row.into_ps()?)),
                None => Ok(None),
            };
        }
        if let Some(name) = path.strip_prefix("backends/") {
            let detected = flynnel::backend::detect::detect_all();
            let found = crate::backends::BackendKind::ENUMERABLE
                .iter()
                .find(|k| format!("{k:?}") == name);
            return match found {
                Some(k) => Ok(Some(
                    crate::backends::row_for(k.to_crate(0), &detected).into_ps()?,
                )),
                None => Ok(None),
            };
        }
        Ok(match path {
            "host/topology" => Some(crate::host::topology_snapshot().into_ps()?),
            "host/cpu" => Some(crate::host::cpu_info_row().into_ps()?),
            "host/cache" => Some(crate::host::cache_allocation_row().into_ps()?),
            // A reading a host can genuinely lack. An empty leaf rather
            // than an absent path, so a script can tell "this host took
            // no measurement" from "no such thing exists".
            "host/latency" => match crate::host::latency_table_row() {
                Some(row) => Some(row.into_ps()?),
                None => None,
            },
            "pool/summary" => Some(crate::pool::pool_snapshot().into_ps()?),
            "pool/spin" => Some(crate::pool::spin_snapshot().into_ps()?),
            "pool/split" => Some(crate::pool::split_snapshot().into_ps()?),
            "calibration/summary" => Some(crate::calibration::calibration_row().into_ps()?),
            "calibration/thresholds" => Some(crate::calibration::threshold_row().into_ps()?),
            // Empty where no calibration directory is configured, the
            // one case Get-FlynnelCalibrationStore refuses. A host that
            // has one and has never calibrated gives a row with
            // Exists false, as the cmdlet does.
            "calibration/store" => match crate::calibration::store_row()? {
                Some(row) => Some(row.into_ps()?),
                None => None,
            },
            "trace/enabled" => Some(crate::observe::trace_state_row().into_ps()?),
            // Every row Get-FlynnelTraceEvent writes, as one object.
            // Get-Content streams them one at a time instead.
            "trace/events" => Some(crate::observe::trace_event_rows().into_ps()?),
            // Present only while a peer is. The container above stays
            // either way, so a script can tell "no peer is running"
            // from "this module has no peer level".
            "peer/summary" => match crate::gpupeer::running_peer_row() {
                Some(row) => Some(row.into_ps()?),
                None => None,
            },
            "peer/watchdog" => match crate::gpupeer::running_peer_watchdog_row() {
                Some(row) => Some(row.into_ps()?),
                None => None,
            },
            // Every row Get-FlynnelGpuLane writes, as one object.
            "peer/lanes" => match crate::gpupeer::running_lane_rows() {
                Some(rows) => Some(rows.into_ps()?),
                None => None,
            },
            _ => None,
        })
    }

    /// The worker a child name spells, or None when no child of that
    /// name is there.
    ///
    /// Matched against the name each row enumerates under rather than
    /// by parsing the segment, so the only names that resolve are the
    /// ones the level lists: "5" finds worker five and "05" finds
    /// nothing, which is what Get-ChildItem showed.
    ///
    /// The external slots a foreign thread pushes through are left out
    /// of the drive. They are real rows and they are not workers, and
    /// a level called `workers` that contains some things that are not is
    /// worse than one that omits them; Get-FlynnelWorker takes them
    /// with a switch, which is how a caller who wants them gets them.
    fn worker_by_name(name: &str) -> Option<crate::pool::WorkerStat> {
        crate::pool::worker_rows(false)
            .into_iter()
            .find(|w| w.index.to_string() == name)
    }

    /// The properties of a container's object, which names it and says
    /// what it contains rather than being empty.
    fn container_properties(path: &str) -> PsResult<Vec<(String, PsObject)>> {
        let name = if path.is_empty() {
            "Flynnel".to_string()
        } else {
            path.rsplit('/').next().unwrap_or(path).to_string()
        };
        Ok(vec![
            ("Name".to_string(), name.into_ps()?),
            ("Path".to_string(), path.replace('/', "\\").into_ps()?),
            ("IsContainer".to_string(), true.into_ps()?),
            (
                "ChildCount".to_string(),
                (Self::children_of(path).len() as i32).into_ps()?,
            ),
        ])
    }

    /// The object shown for a container.
    fn container_value(path: &str) -> PsResult<PsObject> {
        Self::object_of("Flynnel.DriveContainer", Self::container_properties(path)?)
    }

    /// The properties of the object a leaf shows when this host took no
    /// such reading.
    fn unavailable_properties(path: &str) -> PsResult<Vec<(String, PsObject)>> {
        Ok(vec![
            (
                "Name".to_string(),
                path.rsplit('/').next().unwrap_or(path).to_string().into_ps()?,
            ),
            (
                "Unavailable".to_string(),
                "this host took no such reading".to_string().into_ps()?,
            ),
        ])
    }

    /// A `PSObject` of `type_name` with `properties` as notes, in order.
    fn object_of(type_name: &str, properties: Vec<(String, PsObject)>) -> PsResult<PsObject> {
        let obj = pwrs::object::new_psobject(type_name);
        for (name, value) in properties {
            pwrs::object::add_note(&obj, &name, value)?;
        }
        Ok(obj)
    }

    /// Every property of one item's object, in the order it shows them.
    /// A leaf's object is a class this module exports, whose properties
    /// are its type's public ones.
    fn item_properties(path: &str) -> PsResult<Vec<(String, PsObject)>> {
        if Self::is_container(path) {
            return Self::container_properties(path);
        }
        if !Self::is_leaf(path) {
            return Err(PsError::new(
                ErrorCategory::ObjectNotFound,
                "FlynnelDriveNoItem",
                format!("{} is not an item on the Flynnel drive", path.replace('/', "\\")),
            ));
        }
        if path == "trace/events" || path == "peer/lanes" {
            return Err(PsError::new(
                ErrorCategory::InvalidOperation,
                "FlynnelDriveRowsHaveNoProperty",
                format!(
                    "{} has one row for each item rather than one object; read the rows with \
                     Get-Content and their properties from each",
                    path.replace('/', "\\")
                ),
            ));
        }
        let Some(value) = Self::leaf_value(path)? else {
            return Self::unavailable_properties(path);
        };
        let properties = value.call("GetType", &[])?.call("GetProperties", &[])?;
        Vec::<PsObject>::from_ps(&properties)?
            .into_iter()
            .map(|property| {
                let name = String::from_ps(&property.get("Name")?)?;
                let read = value.get(&name)?;
                Ok((name, read))
            })
            .collect()
    }

    /// Every child of one container, containers and leaves together,
    /// in one pass over the tree.
    ///
    /// `pool\workers` is the one level whose children are a reading,
    /// and it is built from one call into the pool rather than one per
    /// child: a boundary crossing per worker would make enumerating a
    /// large pool cost more than the result is worth.
    fn children_of(path: &str) -> Vec<(String, bool)> {
        let mut out = Vec::new();
        for c in CONTAINERS {
            if parent_of(c) == path {
                out.push((c.to_string(), true));
            }
        }
        for l in LEAVES {
            if parent_of(l) == path {
                out.push((l.to_string(), false));
            }
        }
        if path == "pool/workers" {
            for w in crate::pool::worker_rows(false) {
                out.push((format!("pool/workers/{}", w.index), false));
            }
        }
        if path == "sites" {
            for name in Self::site_names() {
                out.push((format!("sites/{name}"), false));
            }
        }
        if path == "backends" {
            for name in Self::backend_names() {
                out.push((format!("backends/{name}"), false));
            }
        }
        if path == "backends/accel-ops" {
            for name in Self::accel_op_names() {
                out.push((format!("backends/accel-ops/{name}"), false));
            }
        }
        // The peer level exists whether or not a peer does. A host
        // with no GPU gets a container that enumerates nothing, not a
        // missing path, because a missing path and a missing device
        // read alike to a script and only one of them is worth
        // retrying.
        if path == "peer" && crate::gpupeer::peer_is_running() {
            out.push(("peer/summary".to_string(), false));
            out.push(("peer/watchdog".to_string(), false));
            out.push(("peer/lanes".to_string(), false));
            out.push(("peer/waves".to_string(), true));
        }
        // With no peer running the level lists no waves.
        if path == "peer/waves"
            && let Some(rows) = crate::gpupeer::running_wave_rows()
        {
            for w in rows {
                out.push((format!("peer/waves/{}", w.id), false));
            }
        }
        out
    }

    /// Every call site the scheduler has materialized: those at a source
    /// location, named by it, then those another native library keyed,
    /// named by the key.
    ///
    /// A site appears only once a dispatch has gotten to it, so an empty
    /// level is a process that has run no work through Flynnel rather
    /// than a level that failed to enumerate.
    fn site_names() -> Vec<String> {
        let mut names: Vec<String> = flynnel::registered_sites()
            .iter()
            .map(Self::located_site_name)
            .collect();
        names.extend(flynnel::registered_keyed_sites().iter().map(Self::keyed_site_name));
        names
    }

    /// A located site's name: its file and line.
    ///
    /// Every separator a path segment cannot contain becomes a hyphen: the
    /// slashes of the file's own path, the colon of a Windows drive
    /// letter, which the crate's absolute source path begins with when
    /// it is built outside the module's directory, and the one a
    /// location puts between file and line. A colon left in the name
    /// would read as a drive separator. The row still has File, Line
    /// and Column, which is what a script reads; the name only has to
    /// be unique and typeable.
    fn located_site_name(e: &flynnel::RegisteredSite) -> String {
        let file = e.location.file().replace(['\\', '/', ':'], "-");
        format!("{file}-{}", e.location.line())
    }

    /// A keyed site's name: `key-` and the key as sixteen hex digits,
    /// which no located name can be, since those begin with a file path.
    fn keyed_site_name(e: &flynnel::RegisteredKeyedSite) -> String {
        format!("key-{:016x}", e.key)
    }

    /// Every backend kind the taxonomy names, whether or not this host
    /// has it. An absent device is a child that exists and reports
    /// Registered false, never a missing child, for the same reason
    /// Get-FlynnelBackend writes a row for it.
    fn backend_names() -> Vec<String> {
        crate::backends::BackendKind::ENUMERABLE
            .iter()
            .map(|k| format!("{k:?}"))
            .collect()
    }

    /// An accelerator operation's name as a path segment: the name it
    /// registered under, with each separator a segment cannot contain
    /// made a hyphen. The row still has the registered name.
    fn accel_op_name(registered: &str) -> String {
        registered.replace(['\\', '/', ':'], "-")
    }

    /// Every accelerator operation registered in this process, which is
    /// none until something registers one, so an empty level is the
    /// ordinary state rather than a level that failed to enumerate.
    fn accel_op_names() -> Vec<String> {
        crate::backends::accel_op_rows()
            .iter()
            .map(|r| Self::accel_op_name(&r.name))
            .collect()
    }

    fn is_container(path: &str) -> bool {
        path.is_empty()
            || CONTAINERS.contains(&path)
            || (path == "peer/waves" && crate::gpupeer::peer_is_running())
    }

    fn is_leaf(path: &str) -> bool {
        if LEAVES.contains(&path) {
            return true;
        }
        if path == "peer/summary" || path == "peer/watchdog" || path == "peer/lanes" {
            return crate::gpupeer::peer_is_running();
        }
        if let Some(id) = path.strip_prefix("peer/waves/") {
            return crate::gpupeer::running_wave_rows()
                .is_some_and(|rows| rows.iter().any(|w| w.id.to_string() == id));
        }
        if let Some(name) = path.strip_prefix("pool/workers/") {
            return Self::worker_by_name(name).is_some();
        }
        if let Some(name) = path.strip_prefix("sites/") {
            return Self::site_names().iter().any(|n| n == name);
        }
        if let Some(name) = path.strip_prefix("backends/accel-ops/") {
            return Self::accel_op_names().iter().any(|n| n == name);
        }
        if let Some(name) = path.strip_prefix("backends/") {
            return Self::backend_names().iter().any(|n| n == name);
        }
        false
    }
}

impl Provider for FlynnelDrive {
    /// The drive exists as soon as the module is imported, because a
    /// scheduler is always there to browse; there is nothing for a
    /// caller to mount.
    fn default_drives() -> PsResult<Vec<(Drive, FlynnelDrive)>> {
        Ok(vec![(
            Drive {
                name: "Flynnel".to_string(),
                root: String::new(),
            },
            FlynnelDrive::default(),
        )])
    }

    /// A second drive over the same scheduler, for a caller who wants
    /// one under another name. It reads the same process, because
    /// there is only one scheduler to read.
    fn new_drive(name: &str, _root: &str) -> PsResult<(Drive, FlynnelDrive)> {
        Ok((
            Drive {
                name: name.to_string(),
                root: String::new(),
            },
            FlynnelDrive::default(),
        ))
    }

    fn item_exists(&mut self, path: &str) -> PsResult<bool> {
        let p = norm(path);
        Ok(Self::is_container(&p) || Self::is_leaf(&p))
    }

    fn is_item_container(&mut self, path: &str) -> PsResult<bool> {
        Ok(Self::is_container(&norm(path)))
    }

    fn get_item(&mut self, path: &str) -> PsResult<Option<Item>> {
        let p = norm(path);
        if Self::is_container(&p) {
            return Ok(Some(Item::container(
                p.replace('/', "\\"),
                Self::container_value(&p)?,
            )));
        }
        if !Self::is_leaf(&p) {
            return Ok(None);
        }
        // A leaf whose reading this host cannot take is still a leaf.
        // Returning None here would make it indistinguishable from a
        // path that does not exist.
        let value = match Self::leaf_value(&p)? {
            Some(v) => v,
            None => Self::object_of("Flynnel.DriveUnavailable", Self::unavailable_properties(&p)?)?,
        };
        Ok(Some(Item::leaf(p.replace('/', "\\"), value)))
    }

    fn get_child_items(&mut self, path: &str, recurse: bool) -> PsResult<Vec<Item>> {
        let p = norm(path);
        if !Self::is_container(&p) {
            return Ok(Vec::new());
        }
        let mut out = Vec::new();
        for (child, is_container) in Self::children_of(&p) {
            if is_container {
                out.push(Item::container(
                    child.replace('/', "\\"),
                    Self::container_value(&child)?,
                ));
                if recurse {
                    out.extend(self.get_child_items(&child, true)?);
                }
            } else if let Some(item) = self.get_item(&child)? {
                out.push(item);
            }
        }
        Ok(out)
    }

    fn has_child_items(&mut self, path: &str) -> PsResult<bool> {
        Ok(!Self::children_of(&norm(path)).is_empty())
    }

    /// A leaf's rows. One object for a leaf that has a single row,
    /// one per event for `trace\events`, whose rows are what
    /// Get-FlynnelTraceEvent writes, and one per lane for `peer\lanes`,
    /// as Get-FlynnelGpuLane writes them; a leaf whose reading the host
    /// cannot take streams nothing rather than a placeholder, because
    /// Get-Content is asked for rows and there are none.
    fn get_content(&mut self, path: &str) -> PsResult<Vec<PsObject>> {
        let p = norm(path);
        if !Self::is_leaf(&p) {
            return Err(PsError::new(
                ErrorCategory::InvalidOperation,
                "FlynnelDriveNotALeaf",
                format!("{p} is not a leaf, so it has no content to read"),
            ));
        }
        if p == "trace/events" {
            return crate::observe::trace_event_rows()
                .into_iter()
                .map(|row| row.into_ps())
                .collect();
        }
        if p == "peer/lanes" {
            return crate::gpupeer::running_lane_rows()
                .unwrap_or_default()
                .into_iter()
                .map(|row| row.into_ps())
                .collect();
        }
        Ok(match Self::leaf_value(&p)? {
            Some(v) => vec![v],
            None => Vec::new(),
        })
    }

    /// The properties of an item's object that `names` names, in the
    /// order asked, or all of them when `names` is empty. A name is
    /// matched without regard to case, as PowerShell matches a property.
    /// A name with a wildcard character takes every property it matches
    /// as -like does, and one matching none adds nothing; a plain name
    /// the object lacks is an error that lists the ones it has.
    fn get_property(&mut self, path: &str, names: &[String]) -> PsResult<Vec<(String, PsObject)>> {
        let p = norm(path);
        let all = Self::item_properties(&p)?;
        if names.is_empty() {
            return Ok(all);
        }
        let mut taken = vec![false; all.len()];
        let mut chosen = Vec::new();
        for wanted in names {
            if crate::wildcard::has_wildcards(wanted)? {
                let pattern = crate::wildcard::Pattern::new(wanted)?;
                for (i, (name, _)) in all.iter().enumerate() {
                    if !taken[i] && pattern.matches(name)? {
                        taken[i] = true;
                        chosen.push(i);
                    }
                }
                continue;
            }
            let Some(i) = all.iter().position(|(name, _)| name.eq_ignore_ascii_case(wanted)) else {
                let known = all.iter().map(|(name, _)| name.as_str()).collect::<Vec<_>>().join(", ");
                return Err(PsError::new(
                    ErrorCategory::ObjectNotFound,
                    "FlynnelDriveNoProperty",
                    format!(
                        "{} has no property named '{wanted}'; its properties are: {known}",
                        p.replace('/', "\\")
                    ),
                ));
            };
            if !taken[i] {
                taken[i] = true;
                chosen.push(i);
            }
        }
        Ok(chosen.into_iter().map(|i| all[i].clone()).collect())
    }
}
