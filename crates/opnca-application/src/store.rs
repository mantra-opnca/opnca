//! The workspace: an approved root directory plus the application state under
//! `<root>/.opnca/`.
//!
//! * Every user-supplied path is canonicalised (resolving symlinks) and must stay inside
//!   the root; the state directory itself is not addressable as user input.
//! * Handles (`ds_…`, `pl_…`, `run_…`, `rv_…`) are 128-bit random values validated on
//!   every lookup, so a handle can never act as a path.
//! * Writes are atomic (temporary file + rename). Imported bytes are content-addressed
//!   and read-only.
//! * `audit.log` records events without subject identifiers or concentration values.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use serde::de::DeserializeOwned;
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::error::{AppError, AppResult, ErrorCode, Stage};

/// Name of the state directory inside the workspace root.
pub const STATE_DIR: &str = ".opnca";

/// Kinds of stored objects, each with its own directory and handle prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ObjectKind {
    Dataset,
    Plan,
    Review,
    Run,
    Comparison,
}

impl ObjectKind {
    pub fn prefix(self) -> &'static str {
        match self {
            Self::Dataset => "ds",
            Self::Plan => "pl",
            Self::Review => "rv",
            Self::Run => "run",
            Self::Comparison => "cmp",
        }
    }
    fn dir(self) -> &'static str {
        match self {
            Self::Dataset => "datasets",
            Self::Plan => "plans",
            Self::Review => "reviews",
            Self::Run => "runs",
            Self::Comparison => "comparisons",
        }
    }
    fn label(self) -> &'static str {
        match self {
            Self::Dataset => "dataset",
            Self::Plan => "plan",
            Self::Review => "review",
            Self::Run => "run",
            Self::Comparison => "comparison",
        }
    }
}

/// An opened workspace.
#[derive(Debug, Clone)]
pub struct Workspace {
    root: PathBuf,
    state: PathBuf,
}

fn denied(message: impl Into<String>) -> AppError {
    AppError::new(ErrorCode::AccessDenied, Stage::Workspace, message)
}

fn io(stage: Stage, path: &Path, e: std::io::Error) -> AppError {
    AppError::internal(stage, format!("{}: {e}", path.display()))
}

/// SHA-256 hex digest of bytes.
pub fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

/// SHA-256 hex digest of a file's bytes.
pub fn sha256_file(path: &Path) -> AppResult<String> {
    let bytes = fs::read(path).map_err(|e| io(Stage::Workspace, path, e))?;
    Ok(sha256_hex(&bytes))
}

/// Current UTC time as RFC 3339 (second precision), without external crates.
pub fn now_rfc3339() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = secs / 86_400;
    let rem = secs % 86_400;
    // Civil-from-days (Howard Hinnant), valid for the proleptic Gregorian calendar.
    let z = days as i64 + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

impl Workspace {
    /// Open (and initialise if needed) the workspace rooted at `root`.
    pub fn open(root: &Path) -> AppResult<Self> {
        let root = root.canonicalize().map_err(|e| {
            AppError::new(
                ErrorCode::NotFound,
                Stage::Workspace,
                format!("workspace root {}: {e}", root.display()),
            )
        })?;
        if !root.is_dir() {
            return Err(AppError::new(
                ErrorCode::InvalidInput,
                Stage::Workspace,
                format!("workspace root {} is not a directory", root.display()),
            ));
        }
        let state = root.join(STATE_DIR);
        for sub in [
            "objects/sha256",
            "datasets",
            "plans",
            "reviews",
            "runs",
            "comparisons",
            "jobs",
            "idempotency",
            "evidence/private",
            "tmp",
        ] {
            fs::create_dir_all(state.join(sub)).map_err(|e| io(Stage::Workspace, &state, e))?;
        }
        Ok(Self { root, state })
    }

    /// The canonical workspace root.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// The state directory.
    pub fn state_dir(&self) -> &Path {
        &self.state
    }

    /// Resolve a user path (relative to the root, or absolute) to an existing file inside
    /// the root. Rejects traversal, symlink escapes and the state directory.
    pub fn resolve_input_file(&self, user_path: &str) -> AppResult<PathBuf> {
        if user_path.is_empty() || user_path.contains('\0') {
            return Err(denied("empty or invalid path"));
        }
        let candidate = Path::new(user_path);
        let joined = if candidate.is_absolute() {
            candidate.to_path_buf()
        } else {
            self.root.join(candidate)
        };
        let canonical = joined.canonicalize().map_err(|_| {
            AppError::new(
                ErrorCode::NotFound,
                Stage::Workspace,
                format!("no such file inside the workspace: {user_path}"),
            )
        })?;
        if !canonical.starts_with(&self.root) {
            return Err(denied(format!(
                "{user_path} resolves outside the approved workspace root"
            )));
        }
        if canonical.starts_with(&self.state) {
            return Err(denied(
                "the .opnca state directory is not readable as input",
            ));
        }
        if !canonical.is_file() {
            return Err(AppError::new(
                ErrorCode::InvalidInput,
                Stage::Workspace,
                format!("{user_path} is not a regular file"),
            ));
        }
        Ok(canonical)
    }

    /// A fresh random handle for `kind`.
    pub fn new_handle(kind: ObjectKind) -> String {
        let mut bytes = [0u8; 16];
        getrandom::fill(&mut bytes).expect("operating-system randomness");
        let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
        format!("{}_{hex}", kind.prefix())
    }

    /// Validate a handle's shape (never a path) and return the object's directory.
    pub fn object_dir(&self, kind: ObjectKind, handle: &str) -> AppResult<PathBuf> {
        let prefix = format!("{}_", kind.prefix());
        let valid = handle.strip_prefix(&prefix).is_some_and(|hex| {
            hex.len() == 32
                && hex
                    .bytes()
                    .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
        });
        if !valid {
            return Err(AppError::new(
                ErrorCode::NotFound,
                Stage::Workspace,
                format!("{handle:?} is not a {} handle", kind.label()),
            ));
        }
        let dir = self.state.join(kind.dir()).join(handle);
        if !dir.is_dir() {
            return Err(AppError::new(
                ErrorCode::NotFound,
                Stage::Workspace,
                format!("no {} {handle} in this workspace", kind.label()),
            ));
        }
        Ok(dir)
    }

    /// Create the directory for a new object and return `(handle, dir)`.
    pub fn create_object(&self, kind: ObjectKind) -> AppResult<(String, PathBuf)> {
        let handle = Self::new_handle(kind);
        let dir = self.state.join(kind.dir()).join(&handle);
        fs::create_dir_all(&dir).map_err(|e| io(Stage::Workspace, &dir, e))?;
        Ok((handle, dir))
    }

    /// Handles of all objects of a kind, sorted.
    pub fn list(&self, kind: ObjectKind) -> Vec<String> {
        let mut out: Vec<String> = fs::read_dir(self.state.join(kind.dir()))
            .map(|rd| {
                rd.filter_map(|e| e.ok())
                    .filter_map(|e| e.file_name().into_string().ok())
                    .filter(|n| n.starts_with(&format!("{}_", kind.prefix())))
                    .collect()
            })
            .unwrap_or_default();
        out.sort();
        out
    }

    /// Directory for scratch files (removed by callers).
    pub fn tmp_dir(&self) -> PathBuf {
        self.state.join("tmp")
    }

    /// Store bytes content-addressed and read-only; returns the SHA-256.
    pub fn put_object(&self, bytes: &[u8]) -> AppResult<String> {
        let digest = sha256_hex(bytes);
        let path = self.object_path(&digest);
        if !path.exists() {
            write_atomic(&path, bytes)?;
            let mut perms = fs::metadata(&path)
                .map_err(|e| io(Stage::Workspace, &path, e))?
                .permissions();
            perms.set_readonly(true);
            let _ = fs::set_permissions(&path, perms);
        }
        Ok(digest)
    }

    /// Path of a stored object by digest.
    pub fn object_path(&self, digest: &str) -> PathBuf {
        self.state.join("objects/sha256").join(digest)
    }

    /// Read a stored object and verify its digest.
    pub fn get_object(&self, digest: &str) -> AppResult<Vec<u8>> {
        let path = self.object_path(digest);
        let bytes = fs::read(&path).map_err(|e| io(Stage::Workspace, &path, e))?;
        if sha256_hex(&bytes) != digest {
            return Err(AppError::new(
                ErrorCode::PlanMismatch,
                Stage::Workspace,
                format!("stored object {digest} has been altered"),
            ));
        }
        Ok(bytes)
    }

    /// Append one redacted audit event: an event name plus handles/digests only.
    pub fn audit(&self, event: &str, fields: &[(&str, &str)]) {
        let mut line = serde_json::Map::new();
        line.insert("at".into(), now_rfc3339().into());
        line.insert("event".into(), event.into());
        for (k, v) in fields {
            line.insert((*k).into(), (*v).into());
        }
        let path = self.state.join("audit.log");
        if let Ok(mut f) = fs::OpenOptions::new().create(true).append(true).open(path) {
            let _ = writeln!(f, "{}", serde_json::Value::Object(line));
        }
    }
}

/// Write bytes atomically (temporary sibling + rename).
pub fn write_atomic(path: &Path, bytes: &[u8]) -> AppResult<()> {
    let dir = path.parent().unwrap_or(Path::new("."));
    fs::create_dir_all(dir).map_err(|e| io(Stage::Workspace, dir, e))?;
    let mut suffix = [0u8; 8];
    getrandom::fill(&mut suffix).expect("operating-system randomness");
    let tmp = dir.join(format!(
        ".{}.{}.tmp",
        path.file_name().and_then(|n| n.to_str()).unwrap_or("f"),
        suffix
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    ));
    fs::write(&tmp, bytes).map_err(|e| io(Stage::Workspace, &tmp, e))?;
    fs::rename(&tmp, path).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        io(Stage::Workspace, path, e)
    })
}

/// Serialize to pretty JSON and write atomically.
pub fn write_json<T: Serialize>(path: &Path, value: &T) -> AppResult<()> {
    let bytes = serde_json::to_vec_pretty(value)
        .map_err(|e| AppError::internal(Stage::Workspace, e.to_string()))?;
    write_atomic(path, &bytes)
}

/// Read and deserialize JSON.
pub fn read_json<T: DeserializeOwned>(path: &Path) -> AppResult<T> {
    let bytes = fs::read(path).map_err(|e| io(Stage::Workspace, path, e))?;
    serde_json::from_slice(&bytes)
        .map_err(|e| AppError::internal(Stage::Workspace, format!("{}: {e}", path.display())))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_traversal_and_symlink_escape() {
        let outside = tempfile::tempdir().unwrap();
        std::fs::write(outside.path().join("secret.csv"), "x").unwrap();
        let root = tempfile::tempdir().unwrap();
        std::fs::write(root.path().join("ok.csv"), "x").unwrap();
        let ws = Workspace::open(root.path()).unwrap();
        assert!(ws.resolve_input_file("ok.csv").is_ok());
        let up = format!(
            "../{}/secret.csv",
            outside.path().file_name().unwrap().to_string_lossy()
        );
        assert_eq!(
            ws.resolve_input_file(&up).unwrap_err().code,
            ErrorCode::AccessDenied
        );
        let abs = outside.path().join("secret.csv");
        assert_eq!(
            ws.resolve_input_file(abs.to_str().unwrap())
                .unwrap_err()
                .code,
            ErrorCode::AccessDenied
        );
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(
                outside.path().join("secret.csv"),
                root.path().join("link.csv"),
            )
            .unwrap();
            assert_eq!(
                ws.resolve_input_file("link.csv").unwrap_err().code,
                ErrorCode::AccessDenied
            );
        }
        std::fs::write(ws.state_dir().join("audit.log"), "x").unwrap();
        assert_eq!(
            ws.resolve_input_file(".opnca/audit.log").unwrap_err().code,
            ErrorCode::AccessDenied
        );
    }

    #[test]
    fn handles_are_not_paths() {
        let root = tempfile::tempdir().unwrap();
        let ws = Workspace::open(root.path()).unwrap();
        for bad in ["../x", "ds_../../etc", "ds_ABC", "pl_0123"] {
            assert!(ws.object_dir(ObjectKind::Dataset, bad).is_err(), "{bad}");
        }
        let (h, _) = ws.create_object(ObjectKind::Dataset).unwrap();
        assert!(ws.object_dir(ObjectKind::Dataset, &h).is_ok());
        assert!(ws.object_dir(ObjectKind::Plan, &h).is_err());
    }

    #[test]
    fn objects_are_content_addressed_and_tamper_evident() {
        let root = tempfile::tempdir().unwrap();
        let ws = Workspace::open(root.path()).unwrap();
        let d = ws.put_object(b"abc").unwrap();
        assert_eq!(d, sha256_hex(b"abc"));
        assert_eq!(ws.get_object(&d).unwrap(), b"abc");
    }

    #[test]
    fn timestamp_shape() {
        let t = now_rfc3339();
        assert_eq!(t.len(), 20);
        assert!(t.ends_with('Z'));
    }
}
