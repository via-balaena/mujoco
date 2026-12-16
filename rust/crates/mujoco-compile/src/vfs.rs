// Copyright 2021-2026 DeepMind Technologies Limited
// Copyright 2026 Via Balaena
// SPDX-License-Identifier: Apache-2.0
//
// Ported to Rust and adapted from MuJoCo (https://github.com/google-deepmind/mujoco).
// Not affiliated with or endorsed by Google DeepMind.

//! Virtual file system (`MjVfs`), lexical path reduction (`FilePath`), and `<include>`
//! cycle/depth guard (`D-INCLUDE-CYCLE`; `src/user/user_vfs.cc` and `FilePath` port).

#![forbid(unsafe_code)]

use core::fmt;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

/// Maximum `<include>` nesting depth before rejecting as a cycle/overflow (`D-INCLUDE-CYCLE`).
pub const MAX_INCLUDE_DEPTH: usize = 64;

/// Errors returned by VFS, path resolution, and include-cycle checks.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VfsError {
    /// Requested resource was not found in the VFS or on disk.
    NotFound(String),
    /// Adding an entry failed because a resource with the same name already exists.
    AlreadyExists(String),
    /// Reading a file from disk failed.
    IoError {
        /// Path that failed to read.
        path: String,
        /// Human-readable error message.
        message: String,
    },
    /// Cyclic `<include>` chain detected (`D-INCLUDE-CYCLE`).
    IncludeCycle(String),
    /// `<include>` nesting depth exceeded [`MAX_INCLUDE_DEPTH`] (`D-INCLUDE-CYCLE`).
    IncludeDepthExceeded {
        /// Path where the depth cap tripped.
        path: String,
        /// Active maximum allowed depth.
        max_depth: usize,
    },
}

impl fmt::Display for VfsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFound(name) => write!(f, "resource not found: '{name}'"),
            Self::AlreadyExists(name) => write!(f, "VFS already contains resource '{name}'"),
            Self::IoError { path, message } => write!(f, "failed to read '{path}': {message}"),
            Self::IncludeCycle(path) => write!(f, "cyclic include detected for '{path}'"),
            Self::IncludeDepthExceeded { path, max_depth } => {
                write!(
                    f,
                    "include recursion depth exceeded maximum ({max_depth}) at '{path}'"
                )
            }
        }
    }
}

impl std::error::Error for VfsError {}

#[inline]
const fn is_sep(b: u8) -> bool {
    b == b'/' || b == b'\\'
}

/// Lexically reduced MuJoCo file path mirroring `mujoco::user::FilePath` (`user_util.cc`).
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
pub struct FilePath(String);

impl FilePath {
    /// Construct a lexically reduced [`FilePath`] (`FilePath::PathReduce`).
    #[must_use]
    pub fn new(raw: &str) -> Self {
        Self(Self::path_reduce(raw))
    }

    /// Combine a base directory/path and a relative (or absolute) subpath (`mjuu_combinePaths`).
    #[must_use]
    pub fn combine(base: &str, child: &str) -> Self {
        if child.is_empty() {
            return Self::new(base);
        }
        if !Self::abs_prefix(child).is_empty() || base.is_empty() {
            return Self::new(child);
        }
        let mut combined = String::with_capacity(base.len() + 1 + child.len());
        combined.push_str(base);
        if !base.as_bytes().last().is_some_and(|&b| is_sep(b)) {
            combined.push('/');
        }
        combined.push_str(child);
        Self::new(&combined)
    }

    /// Extract absolute prefix (`/`, `\`, `C:/`, `scheme:/`, etc.) matching `FilePath::AbsPrefix`.
    #[must_use]
    pub fn abs_prefix(raw: &str) -> &str {
        if raw.is_empty() {
            return "";
        }
        let bytes = raw.as_bytes();
        if is_sep(bytes[0]) {
            return &raw[..1];
        }
        if let Some(pos) = raw.find(":/") {
            return &raw[..pos + 2];
        }
        if let Some(pos) = raw.find(":\\") {
            return &raw[..pos + 2];
        }
        ""
    }

    /// Return `true` if the path starts with an absolute prefix.
    #[must_use]
    pub fn is_abs(&self) -> bool {
        !Self::abs_prefix(&self.0).is_empty()
    }

    /// Lexically collapse `.`, `..`, and duplicate separators matching `FilePath::PathReduce`.
    #[must_use]
    pub fn path_reduce(raw: &str) -> String {
        let abs_prefix = Self::abs_prefix(raw);
        let bytes = raw.as_bytes();
        let mut dirs: Vec<&str> = Vec::new();
        let prefix_len = abs_prefix.len();
        let mut start = prefix_len;

        for i in prefix_len..bytes.len() {
            if is_sep(bytes[i]) {
                let seg = &raw[start..i];
                start = i + 1;
                if seg == ".." && dirs.last().is_some_and(|&d| d != "..") {
                    dirs.pop();
                } else if seg != "." && !seg.is_empty() {
                    dirs.push(seg);
                }
            }
        }
        let tail = &raw[start..];
        if tail == ".." && dirs.last().is_some_and(|&d| d != "..") {
            dirs.pop();
        } else if tail != "." {
            dirs.push(tail);
        }

        let mut out = String::with_capacity(raw.len());
        out.push_str(abs_prefix);
        for (idx, seg) in dirs.iter().enumerate() {
            if idx > 0 {
                out.push('/');
            }
            out.push_str(seg);
        }
        out
    }

    /// Return the underlying normalized string slice.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Return the directory prefix (including trailing `/`), or empty string if no separator exists.
    #[must_use]
    pub fn dir(&self) -> String {
        if let Some(pos) = self.0.rfind(['/', '\\']) {
            self.0[..=pos].to_owned()
        } else {
            String::new()
        }
    }

    /// Return the file basename without directory components (`FilePath::StripPath`).
    #[must_use]
    pub fn strip_path(&self) -> &str {
        if let Some(pos) = self.0.rfind(['/', '\\']) {
            &self.0[pos + 1..]
        } else {
            &self.0
        }
    }

    /// Return the lowercase file extension including leading `.`, or empty string if none.
    #[must_use]
    pub fn ext_lower(&self) -> String {
        let base = self.strip_path();
        if let Some(pos) = base.rfind('.') {
            base[pos..].to_ascii_lowercase()
        } else {
            String::new()
        }
    }

    /// Return the path with its final extension removed (`FilePath::StripExt`).
    #[must_use]
    pub fn strip_ext(&self) -> String {
        let base_start = self.0.rfind(['/', '\\']).map_or(0, |p| p + 1);
        if let Some(dot_rel) = self.0[base_start..].rfind('.') {
            self.0[..base_start + dot_rel].to_owned()
        } else {
            self.0.clone()
        }
    }

    /// Return a lowercased stripped-path key matching `StripPathAndLower` in `user_vfs.cc`.
    #[must_use]
    pub fn vfs_key(raw: &str) -> String {
        let stripped = raw.rfind(['/', '\\']).map_or(raw, |pos| &raw[pos + 1..]);
        stripped.to_ascii_lowercase()
    }
}

/// Canonical include-cycle and recursion-depth tracker (`D-INCLUDE-CYCLE`).
///
/// Tracks canonicalized paths on the active `<include>` stack (resolving symlinks when backed by
/// disk and falling back to lexically reduced [`FilePath`] for VFS/in-memory resources) and
/// enforces [`MAX_INCLUDE_DEPTH`].
#[derive(Clone, Debug)]
pub struct IncludeGuard {
    active: HashSet<String>,
    stack: Vec<String>,
    max_depth: usize,
}

impl Default for IncludeGuard {
    fn default() -> Self {
        Self::new(MAX_INCLUDE_DEPTH)
    }
}

impl IncludeGuard {
    /// Create a new guard with an explicit maximum nesting depth.
    #[must_use]
    pub fn new(max_depth: usize) -> Self {
        Self {
            active: HashSet::new(),
            stack: Vec::new(),
            max_depth,
        }
    }

    /// Canonicalize `path` for cycle detection (follows OS symlinks when present on disk,
    /// otherwise uses lexical [`FilePath::path_reduce`]).
    #[must_use]
    pub fn canonical_key(path: &str) -> String {
        let reduced = FilePath::path_reduce(path);
        if let Ok(canon) = fs::canonicalize(&reduced) {
            canon.to_string_lossy().into_owned()
        } else {
            reduced
        }
    }

    /// Push `path` onto the active include stack.
    ///
    /// # Errors
    /// Returns [`VfsError::IncludeCycle`] if `path` is already active, or
    /// [`VfsError::IncludeDepthExceeded`] if the stack reached `max_depth`.
    pub fn enter(&mut self, path: &str) -> Result<(), VfsError> {
        let key = Self::canonical_key(path);
        if self.active.contains(&key) {
            return Err(VfsError::IncludeCycle(path.to_owned()));
        }
        if self.stack.len() >= self.max_depth {
            return Err(VfsError::IncludeDepthExceeded {
                path: path.to_owned(),
                max_depth: self.max_depth,
            });
        }
        self.active.insert(key.clone());
        self.stack.push(key);
        Ok(())
    }

    /// Pop the most recently entered include path.
    pub fn exit(&mut self) {
        if let Some(key) = self.stack.pop() {
            self.active.remove(&key);
        }
    }

    /// Active include nesting depth.
    #[must_use]
    pub fn depth(&self) -> usize {
        self.stack.len()
    }
}

/// Pure-Rust in-memory Virtual File System mirroring `mjVFS` (`src/user/user_vfs.cc`).
#[derive(Clone, Debug, Default)]
pub struct MjVfs {
    /// Primary exact-reduced-path storage (`FilePath::path_reduce(name) -> bytes`).
    exact: HashMap<String, Vec<u8>>,
    /// Secondary stripped-lowercased index matching `StripPathAndLower` fallback lookup.
    by_basename: HashMap<String, String>,
}

impl MjVfs {
    /// Create an empty virtual file system.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Add an in-memory buffer to the VFS (`mj_addBufferVFS`).
    ///
    /// # Errors
    /// Returns [`VfsError::AlreadyExists`] if an entry with the same reduced name already exists.
    pub fn add_buffer(&mut self, name: &str, data: Vec<u8>) -> Result<(), VfsError> {
        let reduced = FilePath::path_reduce(name);
        if self.exact.contains_key(&reduced) {
            return Err(VfsError::AlreadyExists(reduced));
        }
        let base_key = FilePath::vfs_key(&reduced);
        self.by_basename
            .entry(base_key)
            .or_insert_with(|| reduced.clone());
        self.exact.insert(reduced, data);
        Ok(())
    }

    /// Read a file from disk into the VFS under `vfs_name` (`mj_addFileVFS`).
    ///
    /// # Errors
    /// Returns [`VfsError::IoError`] if disk read fails or [`VfsError::AlreadyExists`] on collision.
    pub fn add_file(&mut self, vfs_name: &str, disk_path: &Path) -> Result<(), VfsError> {
        let bytes = fs::read(disk_path).map_err(|err| VfsError::IoError {
            path: disk_path.display().to_string(),
            message: err.to_string(),
        })?;
        self.add_buffer(vfs_name, bytes)
    }

    /// Remove a resource from the VFS (`mj_deleteFileVFS`), returning `true` if removed.
    pub fn delete_file(&mut self, name: &str) -> bool {
        let reduced = FilePath::path_reduce(name);
        let removed = self.exact.remove(&reduced).is_some();
        if removed {
            let base_key = FilePath::vfs_key(&reduced);
            if self
                .by_basename
                .get(&base_key)
                .is_some_and(|k| k == &reduced)
            {
                self.by_basename.remove(&base_key);
                // Rebind basename fallback if another entry shares it.
                if let Some(other) = self.exact.keys().find(|k| FilePath::vfs_key(k) == base_key) {
                    self.by_basename.insert(base_key, other.clone());
                }
            }
            return true;
        }
        let base_key = FilePath::vfs_key(name);
        if let Some(target) = self.by_basename.remove(&base_key) {
            return self.exact.remove(&target).is_some();
        }
        false
    }

    /// Look up a resource purely inside the VFS (exact reduced path first, then stripped lowercase
    /// basename fallback matching `mjVFS`).
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&[u8]> {
        let reduced = FilePath::path_reduce(name);
        if let Some(bytes) = self.exact.get(&reduced) {
            return Some(bytes.as_slice());
        }
        let base_key = FilePath::vfs_key(&reduced);
        let target = self.by_basename.get(&base_key)?;
        self.exact.get(target).map(Vec::as_slice)
    }

    /// Number of entries currently stored in the VFS.
    #[must_use]
    pub fn len(&self) -> usize {
        self.exact.len()
    }

    /// Return `true` if the VFS contains no entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.exact.is_empty()
    }

    /// Resolve resource `name` from the VFS first, falling back to the OS filesystem when absent.
    ///
    /// # Errors
    /// Returns [`VfsError::NotFound`] or [`VfsError::IoError`] if the resource cannot be loaded.
    pub fn load_resource(&self, name: &str) -> Result<Vec<u8>, VfsError> {
        if let Some(bytes) = self.get(name) {
            return Ok(bytes.to_vec());
        }
        let reduced = FilePath::path_reduce(name);
        let path = Path::new(&reduced);
        if !path.exists() {
            return Err(VfsError::NotFound(reduced));
        }
        fs::read(path).map_err(|err| VfsError::IoError {
            path: reduced,
            message: err.to_string(),
        })
    }
}

/// Resolve `name` using an optional [`MjVfs`] or the OS filesystem.
///
/// # Errors
/// Returns [`VfsError`] if the resource does not exist or cannot be read.
pub fn load_resource_optional(vfs: Option<&MjVfs>, name: &str) -> Result<Vec<u8>, VfsError> {
    if let Some(v) = vfs {
        v.load_resource(name)
    } else {
        let reduced = FilePath::path_reduce(name);
        let path = Path::new(&reduced);
        if !path.exists() {
            return Err(VfsError::NotFound(reduced));
        }
        fs::read(path).map_err(|err| VfsError::IoError {
            path: reduced,
            message: err.to_string(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filepath_reduces_relative_and_absolute_paths() {
        assert_eq!(FilePath::new("a/b/../c/./d.xml").as_str(), "a/c/d.xml");
        assert_eq!(FilePath::new("/a//b/../c.obj").as_str(), "/a/c.obj");
        assert_eq!(FilePath::new("../a/../b.stl").as_str(), "../b.stl");
        assert_eq!(
            FilePath::combine("model/humanoid/", "../shared/floor.xml").as_str(),
            "model/shared/floor.xml"
        );
        assert_eq!(FilePath::new("assets/Mesh.STL").ext_lower(), ".stl");
        assert_eq!(FilePath::new("assets/mesh.obj").strip_ext(), "assets/mesh");
        assert_eq!(FilePath::new("assets/mesh.obj").strip_path(), "mesh.obj");
    }

    #[test]
    fn vfs_lookup_and_include_guard_detect_cycles_and_depth() {
        let mut vfs = MjVfs::new();
        vfs.add_buffer("assets/Box.STL", vec![1, 2, 3]).unwrap();
        assert_eq!(vfs.get("assets/Box.STL"), Some(&[1, 2, 3][..]));
        assert_eq!(vfs.get("box.stl"), Some(&[1, 2, 3][..]));
        assert!(vfs.delete_file("assets/Box.STL"));
        assert!(vfs.is_empty());

        let mut guard = IncludeGuard::new(3);
        guard.enter("root.xml").unwrap();
        guard.enter("sub/../a.xml").unwrap();
        assert_eq!(
            guard.enter("a.xml"),
            Err(VfsError::IncludeCycle("a.xml".to_owned()))
        );
        guard.enter("b.xml").unwrap();
        assert_eq!(
            guard.enter("c.xml"),
            Err(VfsError::IncludeDepthExceeded {
                path: "c.xml".to_owned(),
                max_depth: 3,
            })
        );
        guard.exit();
        guard.enter("c.xml").unwrap();
    }
}
