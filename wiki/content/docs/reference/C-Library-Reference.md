---
title: C Library Reference
weight: 12
---

Every entry the Flynnel C library exports. The entries are the library's own boundary: versions, errors, handles, stop flags and background scopes. An entry that returns `int32_t` returns `FLYNNEL_OK` or an error code, which `flynnel_strerror` names.

| Entry | What it does |
|---|---|
| `flynnel_abi_version` | Returns the ABI version as `(major << 16) \| (minor << 8) \| patch`. |
| `flynnel_version` | Returns the library's version as a static NUL-terminated string, which tracks the flynnel crate's version. |
| `flynnel_strerror` | Returns the name of a code as a static NUL-terminated string, from any thread at any time; a code the library does not return is named as unknown. |
| `flynnel_last_error_detail` | Copies the detail of the last failing call on the calling thread into a buffer of `cap` bytes; the detail describes the most recent failure only right after a call returned a code other than `FLYNNEL_OK`. |
| `flynnel_handle_destroy` | Destroys the object a handle names, of any kind; a call running on it on another thread finishes on its own reference, and the object is freed when that call returns. |
| `flynnel_live_handles` | Writes how many objects handles name now, across every thread. |
| `flynnel_stop_flag_new` | Makes a stop flag, lowered, and writes its handle. |
| `flynnel_stop_flag_raise` | Raises a stop flag: a dispatch in a background scope opened with it stops at its next boundary, whichever thread opened the scope. |
| `flynnel_stop_flag_lower` | Lowers a stop flag, so dispatches in the scopes opened with it run every leaf again. |
| `flynnel_stop_flag_is_raised` | Writes whether a stop flag is raised. |
| `flynnel_background_scope_enter` | Opens a background scope on the calling thread with a stop flag, or with none for `FLYNNEL_HANDLE_NONE`, open until the matching `flynnel_background_scope_leave` on that thread. |
| `flynnel_background_scope_leave` | Closes the innermost background scope open on the calling thread, and returns `FLYNNEL_E_NO_SCOPE_OPEN` when none is. |
| `flynnel_background_scope_depth` | Writes how many background scopes are open on the calling thread. |

## See also

- [Python Package Reference](Python-Package-Reference.md).
- [PowerShell Module Reference](PowerShell-Module-Reference.md).
- [JobPlan Reference](JobPlan-Reference.md).
