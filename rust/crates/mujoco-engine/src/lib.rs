//! Pure-Rust MuJoCo 4.1+ runtime simulation engine (`src/engine/` port).

pub use mujoco_types as types;

/// Return the target MuJoCo header version implemented by `mujoco-engine` (`4001001` for `4.1.1`).
pub const fn engine_version() -> i32 {
    mujoco_types::MJ_VERSION_HEADER
}

/// Return the semantic version string implemented by `mujoco-engine`.
pub const fn engine_version_string() -> &'static str {
    mujoco_types::MJ_VERSION_STRING
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_reports_4_1_1_version() {
        assert_eq!(engine_version(), 4_001_001);
        assert_eq!(engine_version_string(), "4.1.1");
    }
}
