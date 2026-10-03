//! `opnca tensors`: export the aligned analysis tensors (issue #55). Reuses the CSV
//! parser and the conventional BLQ/missingness policy options of `calculate`, but
//! computes no metrics.

use opnca_policy::{BlqPolicy, MissingnessPolicy};
use opnca_types::{TensorSelection, TensorStage};

use opnca_io::input::{self, CsvColumns};
use opnca_io::tensors::{snapshots_for, write_export, ExportContext, SnapshotEngine};

use super::calculate::{blq_choice, default_blq_policy};
use crate::cli::{EngineChoice, MissingnessChoice, TensorStageChoice, TensorsArgs};

pub fn run(args: TensorsArgs) -> Result<(), String> {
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
    let batch = input::batch_from_columns(&raw).map_err(|e| e.to_string())?;

    let engine = match args.engine {
        EngineChoice::Tensor => SnapshotEngine::Tensor,
        EngineChoice::Reference => SnapshotEngine::Reference,
    };
    let snapshots = snapshots_for(&batch, stages, &selection, &blq, missingness, engine)?;

    let manifest_path = write_export(
        &args.output,
        &snapshots,
        &ExportContext {
            engine: engine.label().into(),
            input_file: Some(args.input.clone()),
        },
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
    if let Some(config_path) = &args.config {
        let config = input::load_config(config_path).map_err(|e| e.to_string())?;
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
        let blq = config
            .blq
            .as_ref()
            .map(|b| b.to_policy())
            .transpose()
            .map_err(|e| e.to_string())?
            .unwrap_or_else(default_blq_policy);
        let missingness = config
            .missingness
            .as_ref()
            .map(|m| m.to_policy())
            .transpose()
            .map_err(|e| e.to_string())?
            .unwrap_or(MissingnessPolicy::ExcludeAndBridge);
        return Ok((blq, missingness));
    }
    let missingness = match args.missingness {
        MissingnessChoice::ExcludeAndBridge => MissingnessPolicy::ExcludeAndBridge,
        MissingnessChoice::ExcludeNoBridge => MissingnessPolicy::ExcludeNoBridge,
        MissingnessChoice::MultipleImputation => {
            return Err(
                "opnca tensors exports conventional (observed-only) data; multiple-imputation \
                 tensors are not part of the v1 snapshot schema"
                    .into(),
            )
        }
    };
    Ok((
        BlqPolicy {
            predose: blq_choice(args.blq_predose),
            postdose: blq_choice(args.blq_postdose),
            terminal: blq_choice(args.blq_terminal),
        },
        missingness,
    ))
}
