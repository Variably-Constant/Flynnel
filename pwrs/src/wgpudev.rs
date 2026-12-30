//! wgpu devices a script opens, and the buffers, kernels and launches on them.
//!
//! # What holds what
//!
//! A buffer and a kernel each hold the device that made them, so a device
//! closes once its object and every buffer and kernel of it are disposed or
//! collected. WARP takes one device at a time, so a second open of it is
//! refused until those are gone.
//!
//! # Registration
//!
//! `Register-FlynnelWgpuDevice` puts the device in the process's backend
//! registry under its id. The registry's reference goes with
//! `Unregister-FlynnelWgpuDevice` or with the device object, whichever is
//! first.

use std::sync::Arc;

use pwrs::prelude::*;

use flynnel::backend::registry::{backend_by_id, register_backend, unregister_backend};
use flynnel::backend::wgpu::{
    Binding, Launch, LaunchReport, LaunchSize, SubmitMode, WgpuBackend, WgpuBuffer as DeviceBuffer,
};
use flynnel::backend::{BackendError, BackendRef, DispatchBackend, KernelArg, KernelHandle};

use crate::backends::opened;
use crate::host::arg_err;
use crate::numbers::{NumberType, bytes_if_numbers, bytes_of, bytes_when_given, write_numbers};
use crate::validate::above_zero_u64;
use crate::wildcard::{Pattern, a_wildcard_pattern, has_wildcards};

/// The CLR name of [`WgpuBuffer`], which a binding's value is told apart by.
const BUFFER_TYPE: &str = "Flynnel.WgpuBuffer";

/// A backend's refusal as a terminating error, saying what was being done.
fn refused(doing: &str, e: &BackendError) -> PsError {
    crate::backends::refused("FlynnelWgpu", doing, e)
}

// ---------------------------------------------------------------------
// The device
// ---------------------------------------------------------------------

/// How launches that do not wait get to a device's queue.
#[psenum(name = "Flynnel.WgpuSubmitMode")]
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub enum WgpuSubmitMode {
    /// On the calling thread, which pays the submit.
    #[default]
    Inline,
    /// Through the device's submission thread, so the caller pays a handover
    /// and the launch starts up to one hop later.
    Thread,
}

impl From<WgpuSubmitMode> for SubmitMode {
    fn from(mode: WgpuSubmitMode) -> Self {
        match mode {
            WgpuSubmitMode::Inline => SubmitMode::Inline,
            WgpuSubmitMode::Thread => SubmitMode::Thread,
        }
    }
}

impl From<SubmitMode> for WgpuSubmitMode {
    fn from(mode: SubmitMode) -> Self {
        match mode {
            SubmitMode::Inline => WgpuSubmitMode::Inline,
            SubmitMode::Thread => WgpuSubmitMode::Thread,
        }
    }
}

/// One wgpu adapter opened as a device, with what opening it measured.
#[psclass(name = "Flynnel.WgpuDevice", mode = proxy)]
pub struct WgpuDevice {
    /// Its position in Get-FlynnelWgpuAdapter's list, which is the id the
    /// backend goes by.
    pub device_id: u32,
    /// The adapter's name.
    pub name: String,
    /// The graphics API wgpu gets to it through: Vulkan, Metal, Dx12 or Gl.
    pub api: String,
    /// What kind of device it is: DiscreteGpu, IntegratedGpu, VirtualGpu,
    /// Cpu or Other.
    pub device_type: String,
    /// The driver's name, empty where the API gives none.
    pub driver: String,
    /// More about the driver, empty where the API gives none.
    pub driver_info: String,
    /// The vendor's PCI id, 0 where the API gives none.
    pub vendor: u32,
    /// The device's PCI id, 0 where the API gives none.
    pub device: u32,
    /// Lanes one instruction drives: the smallest subgroup the adapter
    /// reports, at least 1.
    pub simt_width: u32,
    /// Invocations the device can keep in flight, from its limits.
    pub max_threads_in_flight: u32,
    /// The median nanoseconds opening it measured for an empty launch to
    /// finish.
    pub launch_latency_ns: u32,
    /// The upload rate opening it measured.
    pub h2d_bandwidth_bytes_per_sec: u64,
    /// The median nanoseconds opening it measured for one empty dispatch's
    /// submit on the calling thread.
    pub measured_submit_ns: u64,
    /// The median nanoseconds opening it measured from waking a parked thread
    /// to that thread running. Null when no thread could start.
    pub measured_hop_ns: Option<u64>,
    #[psfield(skip)]
    backend: Arc<WgpuBackend>,
    #[psfield(skip)]
    as_dispatch: BackendRef,
}

/// The state of a `Flynnel.WgpuDevice`.
#[psmethods]
impl WgpuDevice {
    /// How launches that do not wait get to the queue now.
    pub fn submit_mode(&self) -> PsResult<WgpuSubmitMode> {
        Ok(self.backend.submit_mode().into())
    }

    /// Whether this device is the backend registered under its id now.
    pub fn registered(&self) -> PsResult<bool> {
        Ok(backend_by_id(&self.as_dispatch.id()).is_some_and(|held| Arc::ptr_eq(&held, &self.as_dispatch)))
    }
}

impl Drop for WgpuDevice {
    fn drop(&mut self) {
        unregister_backend(&self.as_dispatch);
    }
}

/// Opens a wgpu adapter as a device with every feature and limit it has, and
/// measures its launch latency, upload rate and submit cost.
///
/// The device stays open while this object, or any buffer or kernel made from
/// it, is held. Dispose them, or let them be collected, and it closes. WARP
/// takes one device at a time, so a second open of it is refused while those
/// are held; share the object instead.
///
/// # Examples
///
/// `$device = New-FlynnelWgpuDevice -DeviceId 0`
///
/// `$warp = Get-FlynnelWgpuAdapter | Where-Object DeviceType -eq Cpu | Select-Object -First 1 | New-FlynnelWgpuDevice`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "New",
    noun = "FlynnelWgpuDevice",
    alias = "New-FlyWgpuDevice",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.WgpuDevice"]
)]
#[derive(Default)]
pub struct NewFlynnelWgpuDevice {
    /// The adapter's position in Get-FlynnelWgpuAdapter's list.
    #[param(mandatory, position = 0, value_from_pipeline_by_property_name)]
    pub device_id: u32,
}

impl Cmdlet for NewFlynnelWgpuDevice {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let device_id = self.device_id;
        if !ps.should_process(&format!("wgpu adapter {device_id}"), "open it as a device")? {
            return Ok(());
        }
        let backend =
            opened("FlynnelWgpu", &format!("opening wgpu adapter {device_id}"), || {
                WgpuBackend::open(device_id)
            })?;
        let backend = Arc::new(backend);
        let info = backend.adapter_info();
        let caps = backend.capabilities();
        let device = WgpuDevice {
            device_id,
            name: info.name.clone(),
            api: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            driver: info.driver.clone(),
            driver_info: info.driver_info.clone(),
            vendor: info.vendor,
            device: info.device,
            simt_width: caps.simt_width,
            max_threads_in_flight: caps.max_threads_in_flight,
            launch_latency_ns: caps.launch_latency_ns,
            h2d_bandwidth_bytes_per_sec: caps.h2d_bw_bytes_per_sec,
            measured_submit_ns: backend.measured_submit_ns(),
            measured_hop_ns: backend.measured_hop_ns(),
            as_dispatch: backend.clone(),
            backend,
        };
        ps.write(device)
    }
}

/// Sets how a device's launches that do not wait get to its queue, in place of
/// what opening it measured.
///
/// Launches already passed to the submission thread are submitted first. A
/// host that cannot start the thread stays Inline, and a warning reports it.
///
/// # Examples
///
/// `Set-FlynnelWgpuDevice -Device $device -SubmitMode Thread`
///
/// `$device | Set-FlynnelWgpuDevice -SubmitMode Inline -PassThru`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Set",
    noun = "FlynnelWgpuDevice",
    alias = "Set-FlyWgpuDevice",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.WgpuDevice"]
)]
#[derive(Default)]
pub struct SetFlynnelWgpuDevice {
    /// The device to change.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub device: PsProxy<WgpuDevice>,
    /// How its launches that do not wait get to its queue.
    #[param(mandatory, position = 1)]
    pub submit_mode: WgpuSubmitMode,
    /// Write the device after setting it.
    #[param]
    pub pass_thru: bool,
}

impl Cmdlet for SetFlynnelWgpuDevice {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let (device_id, backend) = self.device.with(|d| (d.device_id, Arc::clone(&d.backend)))?;
        let mode = SubmitMode::from(self.submit_mode);
        if !ps.should_process(&format!("wgpu device {device_id}"), &format!("submit its launches {mode:?}"))? {
            return Ok(());
        }
        backend.set_submit_mode(mode);
        if backend.submit_mode() != mode {
            pwrs::warning!(ps, "wgpu device {device_id}'s submission thread could not start, so it stays Inline")?;
        }
        if self.pass_thru {
            ps.write(self.device.object().clone())?;
        }
        Ok(())
    }
}

/// Puts a device in the process's backend registry under its id, replacing any
/// backend registered there, so a plan's hint and an accelerator op's dispatch
/// can get to it.
///
/// The registration lasts until Unregister-FlynnelWgpuDevice or until the
/// device object is disposed or collected.
///
/// # Examples
///
/// `Register-FlynnelWgpuDevice -Device $device`
///
/// `$device = New-FlynnelWgpuDevice 0 | Register-FlynnelWgpuDevice -PassThru`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Register",
    noun = "FlynnelWgpuDevice",
    alias = "Register-FlyWgpuDevice",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.WgpuDevice"]
)]
#[derive(Default)]
pub struct RegisterFlynnelWgpuDevice {
    /// The device to register.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub device: PsProxy<WgpuDevice>,
    /// Write the device after registering it.
    #[param]
    pub pass_thru: bool,
}

impl Cmdlet for RegisterFlynnelWgpuDevice {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let (device_id, backend) = self.device.with(|d| (d.device_id, Arc::clone(&d.as_dispatch)))?;
        if !ps.should_process(&format!("wgpu device {device_id}"), "put it in the process's backend registry")? {
            return Ok(());
        }
        register_backend(backend);
        if self.pass_thru {
            ps.write(self.device.object().clone())?;
        }
        Ok(())
    }
}

/// Takes a device out of the process's backend registry, if it is still the
/// backend registered under its id. A warning says when it was not, and nothing
/// changes then.
///
/// # Examples
///
/// `Unregister-FlynnelWgpuDevice -Device $device`
///
/// `$device | Unregister-FlynnelWgpuDevice -PassThru`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Unregister",
    noun = "FlynnelWgpuDevice",
    alias = "Unregister-FlyWgpuDevice",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.WgpuDevice"]
)]
#[derive(Default)]
pub struct UnregisterFlynnelWgpuDevice {
    /// The device to take out.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub device: PsProxy<WgpuDevice>,
    /// Write the device afterward.
    #[param]
    pub pass_thru: bool,
}

impl Cmdlet for UnregisterFlynnelWgpuDevice {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let (device_id, backend) = self.device.with(|d| (d.device_id, Arc::clone(&d.as_dispatch)))?;
        if !ps.should_process(&format!("wgpu device {device_id}"), "take it out of the process's backend registry")? {
            return Ok(());
        }
        if !unregister_backend(&backend) {
            pwrs::warning!(ps, "wgpu device {device_id} is not the backend registered under its id, so nothing changed")?;
        }
        if self.pass_thru {
            ps.write(self.device.object().clone())?;
        }
        Ok(())
    }
}

/// Waits, with no timeout, until the work submitted to a device so far has
/// finished, then fails with anything the device raised meanwhile.
///
/// # Examples
///
/// `Wait-FlynnelWgpuDevice -Device $device`
///
/// `$device | Wait-FlynnelWgpuDevice`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Wait",
    noun = "FlynnelWgpuDevice",
    alias = "Wait-FlyWgpuDevice",
    output = []
)]
#[derive(Default)]
pub struct WaitFlynnelWgpuDevice {
    /// The device to wait for.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub device: PsProxy<WgpuDevice>,
}

impl Cmdlet for WaitFlynnelWgpuDevice {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let (device_id, backend) = self.device.with(|d| (d.device_id, Arc::clone(&d.backend)))?;
        backend.wait().map_err(|e| refused(&format!("waiting for wgpu device {device_id}"), &e))
    }
}

// ---------------------------------------------------------------------
// Limits
// ---------------------------------------------------------------------

/// One limit a device was opened with.
#[psclass(name = "Flynnel.WgpuLimit")]
#[derive(Clone, Default)]
pub struct WgpuLimit {
    /// The device.
    pub device_id: u32,
    /// The limit's name, such as MaxBindGroups.
    pub name: String,
    /// Its value.
    pub value: u64,
}

/// A snake_case name as PascalCase.
fn to_pascal(name: &str) -> String {
    name.split('_')
        .map(|word| {
            let mut letters = word.chars();
            match letters.next() {
                Some(first) => first.to_uppercase().chain(letters).collect::<String>(),
                None => String::new(),
            }
        })
        .collect()
}

/// A row per field of `limits`' pretty debug form, so every field wgpu's
/// `Limits` has is a row. Refuses a field whose value is not a count.
fn limit_rows(device_id: u32, limits: &impl std::fmt::Debug) -> PsResult<Vec<WgpuLimit>> {
    let text = format!("{limits:#?}");
    let mut rows = Vec::new();
    for line in text.lines() {
        let Some((field, value)) = line.trim().trim_end_matches(',').split_once(": ") else {
            continue;
        };
        let value = value.parse::<u64>().map_err(|e| {
            PsError::new(
                ErrorCategory::InvalidData,
                "FlynnelWgpuLimit",
                format!("the limit {field} reads {value}, which is not a count: {e}"),
            )
            .terminating()
        })?;
        rows.push(WgpuLimit { device_id, name: to_pascal(field), value });
    }
    Ok(rows)
}

/// Reads the limits a device was opened with: every limit of its adapter.
///
/// # Examples
///
/// `Get-FlynnelWgpuLimit -Device $device`
///
/// `$device | Get-FlynnelWgpuLimit -Name MaxCompute*`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Get",
    noun = "FlynnelWgpuLimit",
    alias = "Get-FlyWgpuLimit",
    supports_paging,
    output = ["Flynnel.WgpuLimit"]
)]
#[derive(Default)]
pub struct GetFlynnelWgpuLimit {
    /// The device.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub device: PsProxy<WgpuDevice>,
    /// Only limits with this name, which takes wildcards. A name with no
    /// wildcard that matches no limit is refused.
    #[param(position = 1, validate_with = a_wildcard_pattern)]
    pub name: Option<String>,
}

impl Cmdlet for GetFlynnelWgpuLimit {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let (device_id, backend) = self.device.with(|d| (d.device_id, Arc::clone(&d.backend)))?;
        let mut rows = limit_rows(device_id, backend.limits())?;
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
                    "FlynnelNoWgpuLimit",
                    format!("wgpu has no limit named '{name}'"),
                )
                .terminating());
            }
            rows = kept;
        }
        crate::paging::write_paged(ps, rows)
    }
}

// ---------------------------------------------------------------------
// Buffers
// ---------------------------------------------------------------------

/// Memory on a wgpu device, which holds the device open.
#[psclass(name = "Flynnel.WgpuBuffer", mode = proxy)]
pub struct WgpuBuffer {
    /// The device it is on.
    pub device_id: u32,
    /// Its size in bytes.
    pub bytes: u64,
    /// Whether it can store the counts of an indirect launch.
    pub indirect: bool,
    #[psfield(skip)]
    buffer: Arc<DeviceBuffer>,
    #[psfield(skip)]
    backend: Arc<WgpuBackend>,
}

/// Allocates memory on a wgpu device, which binds as storage or as a uniform.
///
/// -Data takes an array of numbers of one type, such as [float[]], and copies
/// it into the new memory. -Bytes gives a size instead, and the memory is
/// filled with zeros. The size is a nonzero multiple of 4 bytes. Dispose the
/// buffer, or let it be collected, and the memory goes back.
///
/// # Examples
///
/// `$numbers = New-FlynnelWgpuBuffer -Device $device -Data ([float[]](1.5, 2.5, 3.5))`
///
/// `$words = New-FlynnelWgpuBuffer -Device $device -Bytes 4096`
///
/// `$counts = $device | New-FlynnelWgpuBuffer -Bytes 12 -Indirect`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "New",
    noun = "FlynnelWgpuBuffer",
    alias = "New-FlyWgpuBuffer",
    default_parameter_set = "Bytes",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.WgpuBuffer"]
)]
#[derive(Default)]
pub struct NewFlynnelWgpuBuffer {
    /// The device to allocate on.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub device: PsProxy<WgpuDevice>,
    /// Its size in bytes.
    #[param(mandatory, position = 1, set = "Bytes", validate_with = above_zero_u64)]
    pub bytes: u64,
    /// The array of numbers to copy into it, which sets its size.
    #[param(mandatory, set = "Data")]
    pub data: PsObject,
    /// Let it also store the counts of an indirect launch.
    #[param]
    pub indirect: bool,
}

impl Cmdlet for NewFlynnelWgpuBuffer {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let (device_id, backend) = self.device.with(|d| (d.device_id, Arc::clone(&d.backend)))?;
        let data = if self.data.is_null() { None } else { Some(bytes_of(&self.data, "-Data")?) };
        let bytes = data.as_ref().map_or(self.bytes, |data| data.len() as u64);
        if !ps.should_process(&format!("wgpu device {device_id}"), &format!("allocate {bytes} bytes"))? {
            return Ok(());
        }
        let made = if self.indirect { backend.alloc_indirect(bytes) } else { backend.alloc(bytes) };
        let buffer = made
            .and_then(|buffer| {
                if let Some(data) = &data {
                    backend.write(&buffer, 0, data)?;
                }
                Ok(buffer)
            })
            .map_err(|e| refused(&format!("allocating on wgpu device {device_id}"), &e))?;
        ps.write(WgpuBuffer {
            device_id,
            bytes,
            indirect: self.indirect,
            buffer: Arc::new(buffer),
            backend,
        })
    }
}

/// Writes numbers into a wgpu buffer. They land before any work submitted after
/// this call.
///
/// -Data takes an array of numbers of one type, such as [byte[]], [int[]] or
/// [float[]]. Its bytes are copied as they are. An untyped array, such as
/// 1..10, is refused: cast it to the type that the kernel reads. The offset and
/// the size are multiples of 4 bytes, and the numbers have to fit.
///
/// # Examples
///
/// `Write-FlynnelWgpuBuffer -Buffer $words -Data ([uint[]] (1..64))`
///
/// `Write-FlynnelWgpuBuffer -Buffer $words -Data $bytes -Offset 256`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Write",
    noun = "FlynnelWgpuBuffer",
    alias = "Write-FlyWgpuBuffer",
    supports_should_process,
    confirm_impact = "Low",
    output = []
)]
#[derive(Default)]
pub struct WriteFlynnelWgpuBuffer {
    /// The buffer to write into.
    #[param(mandatory, position = 0)]
    pub buffer: PsProxy<WgpuBuffer>,
    /// The array of numbers to write.
    #[param(mandatory, position = 1)]
    pub data: PsObject,
    /// The byte in the buffer to start at. Zero when unset.
    #[param]
    pub offset: u64,
}

impl Cmdlet for WriteFlynnelWgpuBuffer {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let (device_id, buffer, backend) =
            self.buffer.with(|b| (b.device_id, Arc::clone(&b.buffer), Arc::clone(&b.backend)))?;
        let data = bytes_of(&self.data, "-Data")?;
        let (offset, len) = (self.offset, data.len());
        if !ps.should_process(
            &format!("a buffer on wgpu device {device_id}"),
            &format!("overwrite {len} bytes of it at offset {offset}"),
        )? {
            return Ok(());
        }
        backend
            .write(&buffer, offset, &data)
            .map_err(|e| refused(&format!("writing to a buffer on wgpu device {device_id}"), &e))
    }
}

/// Reads a wgpu buffer back once the work submitted so far has written it, and
/// writes it as one array.
///
/// -As names the type of the numbers. Without it the array is a byte[]. The
/// offset and the length are multiples of 4 bytes, and they have to fit the
/// buffer.
///
/// # Examples
///
/// `$results = Read-FlynnelWgpuBuffer -Buffer $numbers -As Single`
///
/// `$words | Read-FlynnelWgpuBuffer -Offset 256 -Length 16`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Read",
    noun = "FlynnelWgpuBuffer",
    alias = "Read-FlyWgpuBuffer",
    output = ["System.Byte[]"]
)]
#[derive(Default)]
pub struct ReadFlynnelWgpuBuffer {
    /// The buffer to read.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub buffer: PsProxy<WgpuBuffer>,
    /// The type of the numbers to return. Byte when unset.
    #[param(position = 1)]
    pub r#as: NumberType,
    /// The byte to start at. Zero when unset.
    #[param]
    pub offset: u64,
    /// How many bytes. The rest of the buffer when unset.
    #[param]
    pub length: Option<u64>,
}

impl Cmdlet for ReadFlynnelWgpuBuffer {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let (device_id, bytes, buffer, backend) =
            self.buffer.with(|b| (b.device_id, b.bytes, Arc::clone(&b.buffer), Arc::clone(&b.backend)))?;
        let length = match self.length {
            Some(length) => length,
            None => bytes.saturating_sub(self.offset),
        };
        write_numbers(ps, self.r#as, length as usize, |out| {
            backend
                .read(&buffer, self.offset, out)
                .map_err(|e| refused(&format!("reading a buffer on wgpu device {device_id}"), &e))
        })
    }
}

// ---------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------

/// What a kernel declares for one binding its entry point uses.
#[psclass(name = "Flynnel.WgpuKernelBinding")]
#[derive(Clone, Default)]
pub struct WgpuKernelBinding {
    /// The binding's variable name, empty when SPIR-V gives it none.
    pub name: String,
    /// Its group.
    pub group: u32,
    /// Its binding within the group.
    pub binding: u32,
    /// Whether the kernel may write it.
    pub writable: bool,
    /// Whether it is a uniform buffer rather than a storage buffer.
    pub uniform: bool,
    /// The fewest bytes it binds: its type's size, with a runtime-sized array
    /// counted as one element.
    pub min_bytes: u64,
}

/// A kernel compiled on a wgpu device, which holds the device open.
#[psclass(name = "Flynnel.WgpuKernel", mode = proxy)]
pub struct WgpuKernel {
    /// The device it is compiled on.
    pub device_id: u32,
    /// Its entry point.
    pub name: String,
    /// Invocations per workgroup in x, y and z.
    pub workgroup_size: Vec<u32>,
    /// What it declares for each binding its entry point uses, in group, then
    /// binding order.
    pub bindings: Vec<WgpuKernelBinding>,
    #[psfield(skip)]
    handle: KernelHandle,
    #[psfield(skip)]
    backend: Arc<WgpuBackend>,
}

impl WgpuKernel {
    /// The handle the device issued for it.
    pub(crate) fn kernel_handle(&self) -> KernelHandle {
        self.handle
    }

    /// The address of the device's backend, which tells it apart from another
    /// device's under the same id.
    pub(crate) fn backend_address(&self) -> *const () {
        Arc::as_ptr(&self.backend) as *const ()
    }
}

/// Compiles a compute kernel on a wgpu device from WGSL text or SPIR-V bytes.
///
/// -Name is the compute entry point in the source. The device takes the source
/// as written, and a kernel that faults or hangs the device can lose it. A
/// kernel stays compiled until the device closes, and a device has room for
/// 1024 of them.
///
/// # Examples
///
/// `$kernel = New-FlynnelWgpuKernel -Device $device -Name hash -Wgsl $text`
///
/// `$kernel = $device | New-FlynnelWgpuKernel -Name hash -SpirV $bytes`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "New",
    noun = "FlynnelWgpuKernel",
    alias = "New-FlyWgpuKernel",
    default_parameter_set = "Wgsl",
    supports_should_process,
    confirm_impact = "Low",
    output = ["Flynnel.WgpuKernel"]
)]
#[derive(Default)]
pub struct NewFlynnelWgpuKernel {
    /// The device to compile on.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub device: PsProxy<WgpuDevice>,
    /// The compute entry point in the source.
    #[param(mandatory, position = 1)]
    pub name: String,
    /// The kernel's WGSL text.
    #[param(mandatory, position = 2, set = "Wgsl")]
    pub wgsl: String,
    /// The kernel's SPIR-V bytes.
    #[param(mandatory, set = "SpirV")]
    pub spir_v: Vec<u8>,
}

impl Cmdlet for NewFlynnelWgpuKernel {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        let _said = crate::notes::say(ps)?;
        let (device_id, backend) = self.device.with(|d| (d.device_id, Arc::clone(&d.backend)))?;
        let name = self.name.clone();
        if !ps.should_process(&format!("wgpu device {device_id}"), &format!("compile kernel {name}"))? {
            return Ok(());
        }
        let source = if self.spir_v.is_empty() { self.wgsl.as_bytes() } else { self.spir_v.as_slice() };
        let doing = format!("compiling on wgpu device {device_id}");
        let handle = backend.register_kernel(&name, source).map_err(|e| refused(&doing, &e))?;
        let workgroup_size = backend.workgroup_size(handle).map_err(|e| refused(&doing, &e))?.to_vec();
        let bindings = backend
            .binding_info(handle)
            .map_err(|e| refused(&doing, &e))?
            .into_iter()
            .map(|info| WgpuKernelBinding {
                name: info.name,
                group: info.group,
                binding: info.binding,
                writable: info.writable,
                uniform: info.uniform,
                min_bytes: info.min_bytes,
            })
            .collect();
        ps.write(WgpuKernel { device_id, name, workgroup_size, bindings, handle, backend })
    }
}

// ---------------------------------------------------------------------
// Launches
// ---------------------------------------------------------------------

/// What one launch ran.
#[psclass(name = "Flynnel.WgpuLaunch")]
#[derive(Clone, Default)]
pub struct WgpuLaunch {
    /// The device.
    pub device_id: u32,
    /// The kernel's entry point.
    pub kernel: String,
    /// The workgroups dispatched in x, y and z, all 0 for an indirect launch.
    pub workgroups: Vec<u32>,
    /// Nanoseconds the device spent in the pass, when -Timed was given and the
    /// device has timestamp queries. Null otherwise.
    pub device_ns: Option<f64>,
    /// Whether the call waited for the work to finish.
    pub waited: bool,
}

/// One binding of a launch, holding what it binds for the call's length.
enum Bound {
    Whole(Arc<DeviceBuffer>),
    Part { buffer: Arc<DeviceBuffer>, offset: u64, size: u64 },
    Host(Vec<u8>),
}

impl Bound {
    fn as_binding(&self) -> Binding<'_> {
        match self {
            Bound::Whole(buffer) => Binding::Buffer(buffer),
            Bound::Part { buffer, offset, size } => Binding::Range { buffer, offset: *offset, size: *size },
            Bound::Host(bytes) => Binding::Host(bytes),
        }
    }
}

/// One positional argument of a launch.
pub(crate) enum Positional {
    I32(i32),
    U32(u32),
    I64(i64),
    U64(u64),
    F32(f32),
    F64(f64),
    Host(Vec<u8>),
    Buffer(Arc<DeviceBuffer>),
}

impl Positional {
    pub(crate) fn as_kernel_arg(&self) -> KernelArg<'_> {
        match self {
            Positional::I32(v) => KernelArg::I32(*v),
            Positional::U32(v) => KernelArg::U32(*v),
            Positional::I64(v) => KernelArg::I64(*v),
            Positional::U64(v) => KernelArg::U64(*v),
            Positional::F32(v) => KernelArg::F32(*v),
            Positional::F64(v) => KernelArg::F64(*v),
            Positional::Host(bytes) => KernelArg::HostSlice(bytes),
            Positional::Buffer(buffer) => KernelArg::Buffer(buffer.as_ref()),
        }
    }
}

/// The buffer inside `value`, refused when `backend` did not make it. `label`
/// names the parameter in a refusal.
fn own_buffer(value: &PsObject, backend: &Arc<WgpuBackend>, label: &str) -> PsResult<Arc<DeviceBuffer>> {
    let (buffer, owner) = PsProxy::<WgpuBuffer>::from_ps(value)?.with(|b| (Arc::clone(&b.buffer), Arc::clone(&b.backend)))?;
    if !Arc::ptr_eq(&owner, backend) {
        return Err(arg_err(format!(
            "{label} is a buffer of another device, and a kernel binds its own device's buffers"
        ))
        .terminating());
    }
    Ok(buffer)
}

/// Whether `value` is a dictionary of any type.
fn is_dictionary(value: &PsObject) -> PsResult<bool> {
    let found = value
        .call("GetType", &[])?
        .call("GetInterface", &["System.Collections.IDictionary".into_ps()?])?;
    Ok(!found.is_null())
}

/// What one `-Binding` entry binds.
fn bound_of(key: &str, value: &PsObject, backend: &Arc<WgpuBackend>) -> PsResult<Bound> {
    let label = format!("-Binding '{key}'");
    let refuse = |why: String| arg_err(format!("{label} {why}")).terminating();
    if value.is_null() {
        return Err(refuse("is $null".to_string()));
    }
    if value.type_name()? == BUFFER_TYPE {
        return Ok(Bound::Whole(own_buffer(value, backend, &label)?));
    }
    if is_dictionary(value)? {
        let table = PsHashtable::from_ps(value)?;
        let buffer = table.get("Buffer")?;
        let size = table.get("Size")?;
        if buffer.is_null() || size.is_null() {
            return Err(refuse("is a table, which needs Buffer and Size, and Offset if it is not 0".to_string()));
        }
        let offset = table.get("Offset")?;
        let offset = if offset.is_null() { 0 } else { u64::from_ps(&offset)? };
        return Ok(Bound::Part {
            buffer: own_buffer(&buffer, backend, &label)?,
            offset,
            size: u64::from_ps(&size)?,
        });
    }
    let name = value.type_name()?;
    match bytes_if_numbers(value, &name)? {
        Some(bytes) => Ok(Bound::Host(bytes)),
        None => Err(refuse(format!(
            "is a {name}, and a binding takes a Flynnel.WgpuBuffer, a table of Buffer, Offset and Size, or an array \
             of numbers of one type, such as [float[]]"
        ))),
    }
}

/// What the `-Arguments` entry at `position` passes. A buffer is refused when
/// `backend` is given and did not make it; without one, the backend a dispatch
/// goes to refuses a buffer it did not make.
pub(crate) fn positional_of(
    position: usize,
    value: &PsObject,
    backend: Option<&Arc<WgpuBackend>>,
) -> PsResult<Positional> {
    let label = format!("-Arguments[{position}]");
    if value.is_null() {
        return Err(arg_err(format!("{label} is $null")).terminating());
    }
    let name = value.type_name()?;
    Ok(match name.as_str() {
        "System.Int32" => Positional::I32(i32::from_ps(value)?),
        "System.UInt32" => Positional::U32(u32::from_ps(value)?),
        "System.Int64" => Positional::I64(i64::from_ps(value)?),
        "System.UInt64" => Positional::U64(u64::from_ps(value)?),
        "System.Single" => Positional::F32(f32::from_ps(value)?),
        "System.Double" => Positional::F64(f64::from_ps(value)?),
        BUFFER_TYPE => Positional::Buffer(match backend {
            Some(backend) => own_buffer(value, backend, &label)?,
            None => PsProxy::<WgpuBuffer>::from_ps(value)?.with(|b| Arc::clone(&b.buffer))?,
        }),
        other => match bytes_if_numbers(value, other)? {
            Some(bytes) => Positional::Host(bytes),
            None => {
                return Err(arg_err(format!(
                    "{label} is a {other}, and a launch takes [int], [uint32], [long], [uint64], [single], \
                     [double], an array of numbers of one type or a Flynnel.WgpuBuffer"
                ))
                .terminating());
            }
        },
    })
}

/// A launch's three-axis size from one to three numbers, the rest at 1.
fn three<T: Copy + From<u8>>(given: &[T], parameter: &str) -> PsResult<[T; 3]> {
    if given.is_empty() || given.len() > 3 {
        return Err(arg_err(format!(
            "-{parameter} takes one to three numbers, x, y and z, and was given {}",
            given.len()
        ))
        .terminating());
    }
    let mut out = [T::from(1); 3];
    out[..given.len()].copy_from_slice(given);
    Ok(out)
}

/// Launches a kernel on its device, waits for it unless -NoWait says not to,
/// and writes what ran.
///
/// -Binding maps each binding the kernel uses, by its variable name or
/// group:binding, to a Flynnel.WgpuBuffer, to a table of Buffer, Offset and Size
/// for part of one, or to a byte array copied to the device for this launch. The
/// size is -Invocations, rounded up to whole workgroups, or -Workgroups, or
/// -IndirectBuffer, whose buffer contains three u32 counts and was made with
/// -Indirect. Fewer than three numbers leave the other axes at 1. -Immediates is
/// the immediate data the kernel reads, from its first byte; zeros fill the rest.
///
/// -Count with -Arguments launches by position instead. Buffers and byte arrays
/// bind in the kernel's group, then binding order, and [int], [uint32], [long],
/// [uint64], [single] and [double] values fill its immediate data in order. Count
/// is the invocations in x.
///
/// The wait has no timeout. With -NoWait, Wait-FlynnelWgpuDevice or a read of a
/// buffer waits instead, and -Timed is refused, since reading a launch's times
/// waits for it. -Timed needs timestamp queries on the device, and DeviceNs is
/// null without them.
///
/// # Examples
///
/// `Invoke-FlynnelWgpuKernel -Kernel $kernel -Binding @{ words = $words } -Invocations 4096 -Immediates $args`
///
/// `Invoke-FlynnelWgpuKernel -Kernel $kernel -Binding @{ words = @{ Buffer = $words; Offset = 256; Size = 64 } } -Workgroups 2, 2`
///
/// `Invoke-FlynnelWgpuKernel -Kernel $kernel -Binding @{ words = $words } -IndirectBuffer $counts -NoWait`
///
/// `$kernel | Invoke-FlynnelWgpuKernel -Count 4096 -Arguments $words, ([uint32]4096), ([uint32]16)`
#[cmdlet(
    help_uri = "https://variably-constant.github.io/Flynnel/docs/reference/powershell-module-reference/",
    verb = "Invoke",
    noun = "FlynnelWgpuKernel",
    alias = "Invoke-FlyWgpuKernel",
    default_parameter_set = "Invocations",
    output = ["Flynnel.WgpuLaunch"],
    as_job = "runtime"
)]
#[derive(Default)]
pub struct InvokeFlynnelWgpuKernel {
    /// The kernel to launch.
    #[param(mandatory, position = 0, value_from_pipeline)]
    pub kernel: PsProxy<WgpuKernel>,
    /// Each binding's resource, by variable name or group:binding.
    #[param(position = 1, set = ["Invocations", "Workgroups", "Indirect"])]
    pub binding: PsHashtable,
    /// Invocations in x, y and z, each rounded up to whole workgroups.
    #[param(mandatory, set = "Invocations")]
    pub invocations: Vec<u64>,
    /// Workgroups in x, y and z.
    #[param(mandatory, set = "Workgroups")]
    pub workgroups: Vec<u32>,
    /// A buffer made with -Indirect, which contains the workgroups in x, y
    /// and z as three u32 the device reads.
    #[param(mandatory, set = "Indirect")]
    pub indirect_buffer: PsProxy<WgpuBuffer>,
    /// The byte in -IndirectBuffer the counts start at, a multiple of 4.
    #[param(set = "Indirect")]
    pub indirect_offset: u64,
    /// The immediate data the kernel reads, as an array of numbers of one type.
    #[param(set = ["Invocations", "Workgroups", "Indirect"])]
    pub immediates: PsObject,
    /// Measure how long the device spent in the pass.
    #[param(set = ["Invocations", "Workgroups", "Indirect"])]
    pub timed: bool,
    /// Invocations in x, for a launch by position.
    #[param(mandatory, set = "Positional")]
    pub count: u32,
    /// The launch's arguments by position.
    #[param(set = "Positional")]
    pub arguments: Vec<PsObject>,
    /// Return once the work is submitted, without waiting for it to finish.
    #[param]
    pub no_wait: bool,
}

/// A second proxy over `object`, or none for a parameter the caller did not
/// give.
fn second_proxy<T>(object: &PsObject) -> PsProxy<T>
where
    PsProxy<T>: FromPs,
{
    if object.is_null() {
        return PsProxy::default();
    }
    match PsProxy::from_ps(object) {
        Ok(proxy) => proxy,
        // from_ps refuses a null object, checked above, and a class not
        // declared as a proxy, and the two classes this takes are declared so.
        Err(refused) => unreachable!("a proxy's own object converts back to one: {refused}"),
    }
}

/// Each record gets to a job's thread as a clone, and a proxy and a table have
/// no clone of their own, so the copy holds second handles to the same objects.
impl Clone for InvokeFlynnelWgpuKernel {
    fn clone(&self) -> Self {
        Self {
            kernel: second_proxy(self.kernel.object()),
            binding: PsHashtable(self.binding.0.clone()),
            invocations: self.invocations.clone(),
            workgroups: self.workgroups.clone(),
            indirect_buffer: second_proxy(self.indirect_buffer.object()),
            indirect_offset: self.indirect_offset,
            immediates: self.immediates.clone(),
            timed: self.timed,
            count: self.count,
            arguments: self.arguments.clone(),
            no_wait: self.no_wait,
        }
    }
}

impl Cmdlet for InvokeFlynnelWgpuKernel {
    fn process(&mut self, ps: &Pipeline<'_>) -> PsResult<()> {
        self.work(ps)
    }
}

impl CmdletJob for InvokeFlynnelWgpuKernel {
    fn process_job(&mut self, job: &JobContext) -> PsResult<()> {
        self.work(job)
    }
}

impl InvokeFlynnelWgpuKernel {
    /// Launches the kernel by name or by position and writes the launch to
    /// `out`: the pipeline, or the command's job under -AsJob.
    fn work(&mut self, out: &impl Streams) -> PsResult<()> {
        let _said = crate::notes::say(out)?;
        if self.timed && self.no_wait {
            return Err(arg_err("reading a launch's times waits for it, so -Timed cannot take -NoWait").terminating());
        }
        let (device_id, name, handle, across, backend) = self.kernel.with(|k| {
            (k.device_id, k.name.clone(), k.handle, k.workgroup_size[0], Arc::clone(&k.backend))
        })?;
        let doing = format!("launching {name} on wgpu device {device_id}");
        let by_position = self.invocations.is_empty()
            && self.workgroups.is_empty()
            && self.indirect_buffer.object().is_null();
        let (workgroups, device_ns) = if by_position {
            let args = self.positional(&backend)?;
            let args: Vec<KernelArg<'_>> = args.iter().map(Positional::as_kernel_arg).collect();
            if self.no_wait {
                backend.dispatch_kernel(handle, self.count, &args)
            } else {
                backend.dispatch_kernel_sync(handle, self.count, &args)
            }
            .map_err(|e| refused(&doing, &e))?;
            ([self.count.div_ceil(across), 1, 1], None)
        } else {
            self.launch_named(handle, &backend).map_err(|e| match e {
                Refusal::Backend(e) => refused(&doing, &e),
                Refusal::Argument(e) => e,
            })?
        };
        out.write(WgpuLaunch {
            device_id,
            kernel: name,
            workgroups: workgroups.to_vec(),
            device_ns,
            waited: !self.no_wait,
        })
    }

    /// The positional arguments, in order.
    fn positional(&self, backend: &Arc<WgpuBackend>) -> PsResult<Vec<Positional>> {
        self.arguments
            .iter()
            .enumerate()
            .map(|(position, value)| positional_of(position, value, Some(backend)))
            .collect()
    }

    /// The named bindings, in the order the table lists them.
    fn bindings(&self, backend: &Arc<WgpuBackend>) -> PsResult<Vec<(String, Bound)>> {
        if self.binding.0.is_null() {
            return Ok(Vec::new());
        }
        let mut bound = Vec::with_capacity(self.binding.len()?);
        for key in self.binding.keys()? {
            let value = self.binding.get(&key)?;
            let resource = bound_of(&key, &value, backend)?;
            bound.push((key, resource));
        }
        Ok(bound)
    }

    /// One launch by name, which returns the workgroups and the device's time.
    fn launch_named(
        &self,
        handle: KernelHandle,
        backend: &Arc<WgpuBackend>,
    ) -> Result<([u32; 3], Option<f64>), Refusal> {
        let bound = self.bindings(backend)?;
        let bindings: Vec<(&str, Binding<'_>)> =
            bound.iter().map(|(key, resource)| (key.as_str(), resource.as_binding())).collect();
        let counts = if self.indirect_buffer.object().is_null() {
            None
        } else {
            Some(own_buffer(self.indirect_buffer.object(), backend, "-IndirectBuffer")?)
        };
        let size = match &counts {
            Some(buffer) => LaunchSize::Indirect { buffer, offset: self.indirect_offset },
            None if self.workgroups.is_empty() => {
                LaunchSize::Invocations(three(&self.invocations, "Invocations")?)
            }
            None => LaunchSize::Workgroups(three(&self.workgroups, "Workgroups")?),
        };
        let immediates = bytes_when_given(&self.immediates, "-Immediates")?;
        let launch = Launch { bindings: &bindings, size, immediates: &immediates, timed: self.timed };
        if self.no_wait {
            return Ok((backend.launch(handle, &launch)?, None));
        }
        let LaunchReport { workgroups, device_ns } = backend.launch_sync(handle, &launch)?;
        Ok((workgroups, device_ns))
    }
}

/// Why a launch by name did not run: a value the cmdlet refused, or the
/// backend's own refusal, which the caller words with what was being launched.
enum Refusal {
    Argument(PsError),
    Backend(BackendError),
}

impl From<PsError> for Refusal {
    fn from(e: PsError) -> Self {
        Refusal::Argument(e)
    }
}

impl From<BackendError> for Refusal {
    fn from(e: BackendError) -> Self {
        Refusal::Backend(e)
    }
}
