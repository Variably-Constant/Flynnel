//! The files a command is given, as full paths.
//!
//! A PowerShell session has a current folder and drives of its own, which the
//! operating system does not have. The file kernels open a path as the system
//! reads it, so a command takes its -Path as a [`FilePaths`], which makes each
//! path full as the session resolves it.
//!
//! The engine converts a record's parameters on the pipeline thread, before a
//! command run with -AsJob sends the record to its job, so a job opens the
//! same files as the command does without -AsJob.

use std::collections::HashMap;
use std::ops::Deref;
use std::path::Path;

use pwrs::prelude::*;

use flynnel::kernels::{Refusal, RefusalId};

/// The files a command was given, by their full paths.
#[derive(Clone, Default)]
pub struct FilePaths {
    /// The full path of each file. It is empty where the session could not
    /// resolve the path, and no system opens an empty path.
    full: Vec<String>,
    /// The paths the session could not resolve, by their position.
    unresolved: HashMap<usize, Unresolved>,
}

/// A path the session could not resolve.
#[derive(Clone)]
struct Unresolved {
    given: String,
    reason: String,
}

impl FilePaths {
    /// The full path of the file at `at`, or the text the command was given
    /// where the session could not resolve it.
    pub(crate) fn name(&self, at: usize) -> &str {
        match self.unresolved.get(&at) {
            Some(path) => &path.given,
            None => &self.full[at],
        }
    }

    /// The error record for the file at `at`, which a kernel refused with
    /// `refusal`. The record's target is the path.
    pub(crate) fn error(&self, at: usize, refusal: Refusal) -> PsResult<PsError> {
        let refusal = match self.unresolved.get(&at) {
            Some(path) => Refusal {
                id: RefusalId::Unreadable,
                message: format!("{} could not be read: {}", path.given, path.reason),
            },
            None => refusal,
        };
        Ok(crate::kernels::refusal_err(refusal).with_target(self.name(at).into_ps()?))
    }
}

impl Deref for FilePaths {
    type Target = [String];

    /// One path per file, as the kernels open it.
    fn deref(&self) -> &[String] {
        &self.full
    }
}

impl PsTyped for FilePaths {
    const CLR_NAME: &'static str = "string[]";
    const VALUE_TYPE: bool = false;
}

impl FromPs for FilePaths {
    fn from_ps(value: &PsObject) -> PsResult<Self> {
        Self::resolved(Vec::from_ps(value)?)
    }
}

impl FilePaths {
    /// The paths `full`, each made full as the session resolves it.
    fn resolved(mut full: Vec<String>) -> PsResult<Self> {
        let mut unresolved = HashMap::new();
        let drives = SystemDrives::now();
        let mut session: Option<PsObject> = None;
        for (at, path) in full.iter_mut().enumerate() {
            if drives.open_as_given(path) {
                continue;
            }
            let session = match &mut session {
                Some(session) => session,
                None => session.insert(session_paths()?),
            };
            match resolve(session, path) {
                Ok(resolved) => *path = resolved,
                Err(refused) => {
                    let given = std::mem::take(path);
                    unresolved.insert(at, Unresolved { given, reason: refused.message });
                }
            }
        }
        Ok(FilePaths { full, unresolved })
    }
}

/// The one file a command was given, by its full path.
#[derive(Clone, Default)]
pub struct FilePath(FilePaths);

impl FilePath {
    /// Everything in the file. The error is the record the file kernels give
    /// for a file they cannot read, and it ends the command.
    pub(crate) fn read(&self) -> PsResult<Vec<u8>> {
        match std::fs::read(&self.0[0]) {
            Ok(bytes) => Ok(bytes),
            Err(why) => {
                let refusal = Refusal {
                    id: RefusalId::Unreadable,
                    message: format!("{} could not be read: {why}", self.0.name(0)),
                };
                Err(self.0.error(0, refusal)?.terminating())
            }
        }
    }
}

impl PsTyped for FilePath {
    const CLR_NAME: &'static str = "string";
    const VALUE_TYPE: bool = false;
}

impl FromPs for FilePath {
    fn from_ps(value: &PsObject) -> PsResult<Self> {
        FilePaths::resolved(vec![String::from_ps(value)?]).map(Self)
    }
}

/// The path object of the session that runs on this thread, which resolves a
/// path from the session's current folder and through its drives.
fn session_paths() -> PsResult<PsObject> {
    PsType::from_name("System.Management.Automation.ScriptBlock")
        .call_static("Create", &["$ExecutionContext.SessionState.Path".into_ps()?])?
        .call("InvokeReturnAsIs", &[])
}

/// The full path of the file that `path` names in the session. An error's
/// message is the reason there is none.
fn resolve(session: &PsObject, path: &str) -> PsResult<String> {
    let resolved = session.call("GetUnresolvedProviderPathFromPSPath", &[path.into_ps()?])?;
    let resolved = String::from_ps(&resolved)?;
    // The FileSystem provider returns a full path. Another provider returns a
    // path of its own, such as HKEY_CURRENT_USER\Software.
    if Path::new(&resolved).is_absolute() {
        return Ok(resolved);
    }
    Err(PsError::new(
        ErrorCategory::InvalidArgument,
        "FlynnelArgument",
        "it is on a drive that has no files",
    ))
}

/// The drives the operating system has.
struct SystemDrives {
    /// Bit 0 is drive A, bit 1 drive B, and so on.
    #[cfg(windows)]
    letters: u32,
}

#[cfg(windows)]
impl SystemDrives {
    fn now() -> Self {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetLogicalDrives() -> u32;
        }
        // SAFETY: the call takes nothing and reads the system's drive table.
        SystemDrives { letters: unsafe { GetLogicalDrives() } }
    }

    /// Whether the system opens `path` as it is: a full path, on a drive the
    /// system has when it names one. New-PSDrive makes a drive that only the
    /// session has.
    fn open_as_given(&self, path: &str) -> bool {
        use std::path::{Component, Prefix};
        let path = Path::new(path);
        if !path.is_absolute() {
            return false;
        }
        match path.components().next() {
            Some(Component::Prefix(prefix)) => match prefix.kind() {
                Prefix::Disk(letter) => {
                    self.letters >> (letter.to_ascii_uppercase() - b'A') & 1 == 1
                }
                Prefix::Verbatim(_)
                | Prefix::VerbatimUNC(..)
                | Prefix::VerbatimDisk(_)
                | Prefix::DeviceNS(_)
                | Prefix::UNC(..) => true,
            },
            _no_prefix => false,
        }
    }
}

#[cfg(not(windows))]
impl SystemDrives {
    fn now() -> Self {
        SystemDrives {}
    }

    /// Whether the system opens `path` as it is: a full path.
    fn open_as_given(&self, path: &str) -> bool {
        Path::new(path).is_absolute()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_path_that_is_not_full_goes_through_the_session() {
        let drives = SystemDrives::now();
        for path in ["file.txt", "folder/file.txt", "~/file.txt", "Temp:/file.txt", ""] {
            assert!(!drives.open_as_given(path), "{path}");
        }
    }

    #[cfg(windows)]
    #[test]
    fn a_full_path_goes_through_the_session_only_on_a_drive_the_system_does_not_have() {
        let drives = SystemDrives { letters: 0b100 };
        for path in [r"C:\file.txt", r"c:\file.txt", r"\\server\share\file.txt", r"\\?\C:\file.txt"] {
            assert!(drives.open_as_given(path), "{path}");
        }
        for path in [r"D:\file.txt", r"C:file.txt", r"\file.txt"] {
            assert!(!drives.open_as_given(path), "{path}");
        }
    }

    #[cfg(not(windows))]
    #[test]
    fn a_full_path_is_opened_as_it_is() {
        assert!(SystemDrives::now().open_as_given("/folder/file.txt"));
    }

    #[test]
    fn a_path_the_session_could_not_resolve_keeps_its_text_and_its_place() {
        let refused = Unresolved {
            given: "None:/b".into(),
            reason: "there is no drive None".into(),
        };
        let paths = FilePaths {
            full: vec!["/a".into(), String::new(), "/c".into()],
            unresolved: HashMap::from([(1, refused)]),
        };
        assert_eq!((0..3).map(|at| paths.name(at)).collect::<Vec<_>>(), ["/a", "None:/b", "/c"]);
        assert_eq!(paths.len(), 3);
        assert_eq!(paths[1], "", "no system opens an empty path");
    }
}
