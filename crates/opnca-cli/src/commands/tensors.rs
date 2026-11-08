//! `opnca tensors`: export the aligned analysis tensors (issue #55). Reuses the CSV
//! parser and resolves its conventional BLQ/missingness policy with the same shared
//! resolver as `calculate`, but computes no metrics.

use opnca_policy::{BlqPolicy, MissingnessPolicy};
use opnca_types::{TensorSelection, TensorStage};

use opnca_io::grouping;
use opnca_io::input::{self, CsvColumns};
use opnca_io::tensors::{snapshots_for, write_export_grouped, ExportContext, SnapshotEngine};

use crate::cli::{EngineChoice, MissingnessChoice, TensorStageChoice, TensorsArgs};
use opnca_application::config::load_config_layer;
use opnca_application::resolve::{resolve, Layer, LayerKind, ResolveInput};

pub fn run(args: TensorsArgs) -> Result<(), String> {
    // Input metadata, validated before any file is read; never a scientific setting.
    let units = args.units.to_spec()?;
    let (blq, missingness) = policies(&args)?;

    let stages: &[TensorStage] = match args.stage {
        TensorStageChoice::Input => &[TensorStage::Input],
        TensorStageChoice::Prepared => &[TensorStage::Prepared],
        TensorStageChoice::Both => &[TensorStage::Input, TensorStage::Prepared],
    };
    let selection = match &args.fields {
        Some(fields) => TensorSelection::only(fields.iter().map(|f| f.trim())),
        None => TensorSelection::all(),
    };
    selection.validate(stages)?;

    let columns = CsvColumns {
        id: args.id_col.clone(),
        actual_time: args.time_col.clone(),
        nominal_time: args.nominal_time_col.clone(),
        concentration: args.conc_col.clone(),
        dose: args.dose_col.clone(),
        route: args.route_col.clone(),
        infusion_duration: None,
        lloq: args.lloq_col.clone(),
        blq: args.blq_col.clone(),
        missing: args.missing_col.clone(),
        excluded: args.excluded_col.clone(),
        interval: None,
    };
    let raw = input::read_csv(&args.input, &columns).map_err(|e| e.to_string())?;
    let groups = grouping::read_profile_groups(&args.input, &args.id_col, &args.group_cols)
        .map_err(|e| e.to_string())?;
    for line in groups.missing_notes() {
        eprintln!("{line}");
    }
    let batch = input::batch_from_columns_with_units(&raw, &units).map_err(|e| e.to_string())?;

    let engine = match args.engine {
        EngineChoice::Tensor => SnapshotEngine::Tensor,
        EngineChoice::Reference => SnapshotEngine::Reference,
    };
    let snapshots = snapshots_for(&batch, stages, &selection, &blq, missingness, engine)?;

    let manifest_path = write_export_grouped(
        &args.output,
        &snapshots,
        &ExportContext {
            engine: engine.label().into(),
            input_file: Some(args.input.clone()),
        },
        &groups,
    )
    .map_err(|e| e.to_string())?;

    let n_tensors: usize = snapshots.iter().map(|s| s.tensors.len()).sum();
    println!(
        "wrote {} tensor(s) across {} snapshot(s) to {} (manifest: {})",
        n_tensors,
        snapshots.len(),
        args.output.display(),
        manifest_path.display()
    );
    Ok(())
}

fn policies(args: &TensorsArgs) -> Result<(BlqPolicy, MissingnessPolicy), String> {
    if matches!(args.missingness, MissingnessChoice::MultipleImputation) {
        return Err(
            "opnca tensors exports conventional (observed-only) data; multiple-imputation \
             tensors are not part of the v1 snapshot schema"
                .into(),
        );
    }
    // Model-assisted configs are rejected before their sections are validated.
    if let Some(path) = &args.config {
        let config = input::load_config(path).map_err(|e| e.to_string())?;
        if config.censored.is_some()
            || config
                .missingness
                .as_ref()
                .is_some_and(|m| m.policy == "multiple-imputation")
        {
            return Err(
                "opnca tensors exports conventional (observed-only) data; remove the [censored] \
                 section / multiple-imputation policy from the config"
                    .into(),
            );
        }
    }
    // The shared resolver: the config (if any) or the BLQ/missingness flags. clap already
    // forbids combining `--config` with those flags.
    let config = args
        .config
        .as_deref()
        .map(load_config_layer)
        .transpose()
        .map_err(|e| e.to_string())?;
    let mut cli = Layer::new(LayerKind::Cli, "the command line");
    if config.is_none() {
        cli.set_flag("blq.predose", tok(args.blq_predose), "--blq-predose")
            .set_flag("blq.postdose", tok(args.blq_postdose), "--blq-postdose")
            .set_flag("blq.terminal", tok(args.blq_terminal), "--blq-terminal")
            .set_flag(
                "missingness.policy",
                tok(args.missingness),
                "--missing-policy",
            );
    }
    let plan = resolve(&ResolveInput {
        metrics: Vec::new(),
        config,
        cli: Some(cli),
        request: None,
    })
    .map_err(|e| e.to_string())?;
    let analysis = plan.effective().map_err(|e| e.to_string())?;
    if analysis.censored.is_some()
        || plan.value("missingness.policy").and_then(|v| v.as_str()) == Some("multiple-imputation")
    {
        return Err(
            "opnca tensors exports conventional (observed-only) data; remove the [censored] \
             section / multiple-imputation policy from the config"
                .into(),
        );
    }
    for line in plan.notice_lines() {
        eprintln!("{line}");
    }
    Ok((analysis.blq, analysis.missingness))
}

fn tok<T: clap::ValueEnum>(v: T) -> serde_json::Value {
    serde_json::json!(v
        .to_possible_value()
        .expect("value enums have no skipped variants")
        .get_name())
}
