//! The R API catalogue (`r_api.json`).

use serde_json::Value;

/// The embedded catalogue text.
pub const R_API_JSON: &str = include_str!("r_api.json");

fn catalogue() -> Value {
    serde_json::from_str(R_API_JSON).expect("r_api.json is valid JSON (checked by tests)")
}

/// The catalogue (`function = None`) or one function's entry, with the catalogue's
/// package, version and conventions attached. An unknown function name is an error
/// listing the catalogued ones.
pub fn r_api(function: Option<&str>) -> Result<Value, String> {
    let all = catalogue();
    let Some(name) = function else {
        return Ok(all);
    };
    let functions = all["functions"].as_array().cloned().unwrap_or_default();
    match functions.iter().find(|f| f["name"] == name) {
        Some(f) => Ok(serde_json::json!({
            "schema_version": all["schema_version"],
            "package": all["package"],
            "package_version": all["package_version"],
            "conventions": all["conventions"],
            "function": f,
        })),
        None => Err(format!(
            "no catalogued R function {name:?}; known: {}",
            functions
                .iter()
                .filter_map(|f| f["name"].as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )),
    }
}
