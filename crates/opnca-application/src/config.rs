//! TOML analysis configs as settings layers.
//!
//! * `schema_version = 1` keeps its legacy semantics exactly: it is loaded and validated
//!   by `opnca_io::input::load_config` (so its messages and defaults are unchanged), and
//!   then every key is checked against the v1 schema (unknown keys are errors). Section
//!   defaults that differ from the canonical defaults are recorded with origin
//!   [`Origin::ConfigV1Default`].
//! * `schema_version = 2` is the typed [`AnalysisSettings`] schema shared with MCP
//!   requests: strict, canonical defaults, no inert fields.

use std::path::Path;

use serde_json::Value;

use crate::error::{AppError, AppResult, ErrorCode, Stage};
use crate::resolve::{Layer, LayerKind, Origin};
use crate::settings::{self, flatten, AnalysisSettings};

fn io_err(e: impl std::fmt::Display) -> AppError {
    AppError::new(ErrorCode::InvalidSetting, Stage::Settings, e.to_string())
}

/// Load a TOML config as a settings layer.
pub fn load_config_layer(path: &Path) -> AppResult<Layer> {
    let raw = std::fs::read_to_string(path).map_err(|source| {
        io_err(opnca_io::IoError::Read {
            path: path.display().to_string(),
            source,
        })
    })?;
    let table: toml::Value = toml::from_str(&raw).map_err(|source| {
        io_err(opnca_io::IoError::Toml {
            path: path.display().to_string(),
            source,
        })
    })?;
    match table
        .get("schema_version")
        .and_then(toml::Value::as_integer)
    {
        Some(2) => load_v2(path, table),
        // v1 and anything else go through the v1 loader, which reports wrong versions.
        _ => load_v1(path, &table),
    }
}

fn load_v2(path: &Path, mut table: toml::Value) -> AppResult<Layer> {
    if let Some(t) = table.as_table_mut() {
        t.remove("schema_version");
    }
    let settings: AnalysisSettings = table.try_into().map_err(|e: toml::de::Error| {
        AppError::new(
            ErrorCode::UnknownSetting,
            Stage::Settings,
            format!("toml config error in {}: {e}", path.display()),
        )
    })?;
    let mut layer = Layer::new(LayerKind::ConfigV2, path.display().to_string());
    for (key, value) in settings.to_flat() {
        layer.set(&key, value);
    }
    Ok(layer)
}

fn load_v1(path: &Path, table: &toml::Value) -> AppResult<Layer> {
    let config = opnca_io::input::load_config(path).map_err(|e| {
        let mut err = io_err(&e);
        if matches!(e, opnca_io::IoError::UnsupportedSchemaVersion { .. }) {
            err.message.push_str(" (or 2)");
        }
        err
    })?;

    // Validate exactly as `opnca calculate` always has, in the same order, so invalid
    // values keep their messages.
    let multiple_imputation = config
        .missingness
        .as_ref()
        .is_some_and(|section| section.policy == "multiple-imputation");
    if multiple_imputation {
        config
            .imputation
            .as_ref()
            .ok_or_else(|| {
                AppError::new(
                    ErrorCode::InvalidSetting,
                    Stage::Settings,
                    "[missingness].policy = \"multiple-imputation\" requires an [imputation] section",
                )
                .field("imputation")
            })?
            .to_policy()
            .map_err(io_err)?;
    } else if let Some(section) = &config.censored {
        section.to_policy().map_err(io_err)?;
    }
    config.integration.to_policy().map_err(io_err)?;
    config.terminal.to_policy().map_err(io_err)?;
    if let Some(blq) = &config.blq {
        blq.to_policy().map_err(io_err)?;
    }
    if let Some(m) = &config.missingness {
        m.to_policy().map_err(io_err)?;
    }

    // Strict key check against the v1 schema.
    let present = flatten(&toml_to_json(table));
    for key in present.keys() {
        if key == "schema_version" {
            continue;
        }
        if !settings::spec(key).is_some_and(|s| s.in_v1) {
            let hint = if settings::spec(key).is_some_and(|s| s.in_v2) {
                " (it is available in schema_version = 2)"
            } else {
                ""
            };
            return Err(AppError::new(
                ErrorCode::UnknownSetting,
                Stage::Settings,
                format!(
                    "unknown key {key} in {} (config schema_version = 1){hint}",
                    path.display()
                ),
            )
            .field(key.clone()));
        }
    }

    // Effective v1 values, including its section defaults.
    let with_defaults = flatten(&serde_json::to_value(&config).map_err(io_err)?);
    let mut layer = Layer::new(LayerKind::ConfigV1, path.display().to_string());
    let section_present = |s: &str| table.get(s).is_some();
    for (key, value) in &with_defaults {
        let Some(spec) = settings::spec(key) else {
            continue;
        };
        if !spec.in_v1 {
            continue;
        }
        let section = key.split('.').next().unwrap_or_default();
        // Optional sections contribute only when written.
        if matches!(section, "censored" | "imputation" | "memory") && !section_present(section) {
            continue;
        }
        // Optional engine fields contribute only when written.
        if matches!(
            key.as_str(),
            "engine.backend" | "engine.precision" | "engine.reference_terminal"
        ) && !present.contains_key(key)
        {
            continue;
        }
        let origin = if present.contains_key(key) {
            Origin::Config
        } else {
            Origin::ConfigV1Default
        };
        layer.set_with_origin(key, value.clone(), origin);
    }
    // Absent optional v1 sections fall back to their fixed v1 behaviour.
    if !section_present("route") {
        layer.set_with_origin(
            "route.require_identifiable_systemic_volume",
            Value::Bool(true),
            Origin::ConfigV1Default,
        );
    }
    if !section_present("blq") {
        for (k, v) in [
            ("blq.predose", "zero"),
            ("blq.postdose", "exclude"),
            ("blq.terminal", "exclude"),
        ] {
            layer.set_with_origin(k, Value::String(v.into()), Origin::ConfigV1Default);
        }
    }
    if !section_present("missingness") {
        layer.set_with_origin(
            "missingness.policy",
            Value::String("exclude-and-bridge".into()),
            Origin::ConfigV1Default,
        );
    }
    // v1 has no blq.analysis key: a [censored] section selects the censored analysis.
    let (analysis, origin) = if config.censored.is_some() {
        ("censored-lognormal", Origin::Config)
    } else {
        ("conventional", Origin::ConfigV1Default)
    };
    layer.set_with_origin("blq.analysis", Value::String(analysis.into()), origin);
    Ok(layer)
}

fn toml_to_json(value: &toml::Value) -> Value {
    serde_json::to_value(value).unwrap_or(Value::Null)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolve::{resolve, ResolveInput};

    fn write(dir: &tempfile::TempDir, name: &str, body: &str) -> std::path::PathBuf {
        let p = dir.path().join(name);
        std::fs::write(&p, body).unwrap();
        p
    }

    const V1_MIN: &str = "schema_version = 1\n[engine]\nname = \"tensor\"\n[integration]\nmethod = \"linear\"\n[terminal]\nmin_points = 3\n";

    #[test]
    fn v1_keeps_legacy_defaults_with_origin() {
        let dir = tempfile::tempdir().unwrap();
        let layer = load_config_layer(&write(&dir, "a.toml", V1_MIN)).unwrap();
        let plan = resolve(&ResolveInput {
            metrics: vec!["lambda_z".into()],
            config: Some(layer),
            ..Default::default()
        })
        .unwrap();
        let tol = &plan.settings["terminal.adjusted_r2_tolerance"];
        assert_eq!(tol.value.as_f64(), Some(0.0));
        assert_eq!(tol.origin, Origin::ConfigV1Default);
        assert_eq!(plan.settings["integration.method"].origin, Origin::Config);
        let e = plan.effective().unwrap();
        assert!(!e.terminal.require_positive_lambda);
        // Memory is not part of the v1 layer when [memory] is absent: CLI default applies.
        assert_eq!(e.memory.max_memory_bytes, Some(512 * 1024 * 1024));
    }

    #[test]
    fn v1_unknown_key_is_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let body = format!("{V1_MIN}min_point = 4\n");
        let err = load_config_layer(&write(&dir, "a.toml", &body)).unwrap_err();
        assert_eq!(err.code, ErrorCode::UnknownSetting);
        assert!(
            err.message.contains("terminal.min_point"),
            "{}",
            err.message
        );
    }

    #[test]
    fn v1_engine_name_is_honoured() {
        let dir = tempfile::tempdir().unwrap();
        let body = V1_MIN.replace("\"tensor\"", "\"reference\"");
        let layer = load_config_layer(&write(&dir, "a.toml", &body)).unwrap();
        let plan = resolve(&ResolveInput {
            metrics: vec!["cmax".into()],
            config: Some(layer),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(
            plan.effective().unwrap().engine_label(),
            "reference:rolling"
        );
    }

    #[test]
    fn v1_inert_sections_are_notices() {
        let dir = tempfile::tempdir().unwrap();
        let body = format!("{V1_MIN}[imputation]\nreplicates = 4\n");
        let layer = load_config_layer(&write(&dir, "a.toml", &body)).unwrap();
        let plan = resolve(&ResolveInput {
            metrics: vec!["cmax".into()],
            config: Some(layer),
            ..Default::default()
        })
        .unwrap();
        assert!(plan
            .notices
            .iter()
            .any(|n| n.key.as_deref() == Some("[imputation]")));
    }

    #[test]
    fn v2_is_strict_and_uses_canonical_defaults() {
        let dir = tempfile::tempdir().unwrap();
        let ok = write(
            &dir,
            "b.toml",
            "schema_version = 2\n[integration]\nmethod = \"linear\"\n",
        );
        let plan = resolve(&ResolveInput {
            metrics: vec!["lambda_z".into()],
            config: Some(load_config_layer(&ok).unwrap()),
            ..Default::default()
        })
        .unwrap();
        assert_eq!(
            plan.settings["terminal.adjusted_r2_tolerance"]
                .value
                .as_f64(),
            Some(1e-4)
        );
        let bad = write(
            &dir,
            "c.toml",
            "schema_version = 2\n[integration]\nbridge_missing = true\n",
        );
        assert_eq!(
            load_config_layer(&bad).unwrap_err().code,
            ErrorCode::UnknownSetting
        );
        let inert = write(
            &dir,
            "d.toml",
            "schema_version = 2\n[censored]\nshortlist_size = 3\n",
        );
        let err = resolve(&ResolveInput {
            metrics: vec!["cmax".into()],
            config: Some(load_config_layer(&inert).unwrap()),
            ..Default::default()
        })
        .unwrap_err();
        assert_eq!(err.code, ErrorCode::InertSetting);
    }
}
