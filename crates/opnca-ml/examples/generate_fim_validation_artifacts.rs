//! Evaluates FIM analysis, base model identification, and robust initial estimate (IE) provision
//! on real clinical/preclinical datasets (Theophylline, Indomethacin, Cefamandole, Warfarin) and
//! the multi-mechanism Neural-ODE synthetic corpus.
//!
//! Outputs:
//! - `validation/ml/fim_analysis/theoph_base_model_identification.json`
//! - `validation/ml/fim_analysis/indometh_base_model_identification.json`
//! - `validation/ml/fim_analysis/cefamandole_base_model_identification.json`
//! - `validation/ml/fim_analysis/warfarin_multiprofile_benchmark.json`
//! - `validation/ml/fim_analysis/corpus_fim_evaluation_report.json`
//! - `validation/ml/fim_analysis/fim_model_comparison_table.csv`
//! - `validation/ml/fim_analysis/robust_initial_estimates_comparison.csv`

use std::collections::HashMap;
use std::fs::{create_dir_all, write};
use std::path::PathBuf;
use std::time::Instant;

use opnca_io::input::{read_csv, CsvColumns};
use opnca_ml::data::synthetic::{generate_synthetic_corpus, SyntheticCorpusConfig};
use opnca_ml::geometry::*;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== Generating FIM Analysis & Base Model Identification Artifacts ===");

    let root_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let out_dir = root_dir.join("validation/ml/fim_analysis");
    create_dir_all(&out_dir)?;

    let error_structure = ResidualErrorStructure::Combined {
        sigma_add: 0.05,
        sigma_prop: 0.08,
    };

    let mut single_profile_benchmarks: Vec<serde_json::Value> = Vec::new();
    let mut model_comparison_rows = Vec::new();
    let mut ie_comparison_rows = Vec::new();

    // 1. Theophylline Dataset (Oral Single Dose)
    println!("\nEvaluating Theophylline dataset (Oral)...");
    let _theoph_path = root_dir.join("docs/assets/data/theoph_sample.csv");
    let theoph_times = vec![
        0.0, 0.25, 0.57, 1.12, 2.02, 3.82, 5.10, 7.03, 9.05, 12.12, 24.37,
    ];
    let theoph_concs = vec![
        0.0, 2.84, 6.57, 10.50, 9.66, 8.58, 8.36, 7.47, 6.89, 5.94, 3.28,
    ];
    let theoph_dose = 320.0;

    let t_theoph = Instant::now();
    let theoph_report = identify_base_model(
        &theoph_times,
        &theoph_concs,
        theoph_dose,
        AdministrationRoute::Oral,
        &error_structure,
    )?;
    let theoph_elapsed_ms = t_theoph.elapsed().as_micros() as f64 / 1000.0;
    println!(
        "  Theophylline: identify_base_model in {:.2} ms ({} candidates, {} obs)",
        theoph_elapsed_ms,
        theoph_report.ranked_candidates.len(),
        theoph_times.len()
    );
    single_profile_benchmarks.push(serde_json::json!({
        "dataset": "Theophylline",
        "route": "Oral",
        "n_obs": theoph_times.len(),
        "n_candidates": theoph_report.ranked_candidates.len(),
        "recommended_model": format!("{}", theoph_report.recommended_model),
        "elapsed_ms": theoph_elapsed_ms,
    }));

    let theoph_json = out_dir.join("theoph_base_model_identification.json");
    write(&theoph_json, serde_json::to_string_pretty(&theoph_report)?)?;
    println!("Wrote {}", theoph_json.display());

    for cand in &theoph_report.ranked_candidates {
        let is_rec = cand.model_type == theoph_report.recommended_model;
        let bw_curv = cand
            .curvature_diagnostics
            .as_ref()
            .map(|c| format!("{:.3}", c.max_intrinsic_curvature))
            .unwrap_or_else(|| "N/A".into());

        model_comparison_rows.push(format!(
            "Theophylline,Oral,{},{},{:.2},{:.2},{:.2},{:.1},{:.1}%,{},{}",
            cand.model_type,
            cand.parameter_names.join(";"),
            cand.wrss,
            cand.aic,
            cand.gic,
            cand.fim_diagnostics.condition_number,
            cand.fim_diagnostics.max_rse_pct,
            bw_curv,
            if is_rec { "YES" } else { "NO" }
        ));
    }

    let theoph_ie = provide_robust_initial_estimates(
        &theoph_times,
        &theoph_concs,
        theoph_dose,
        ModelCandidateType::OneCompOral,
        &error_structure,
    )?;
    ie_comparison_rows.push(format!(
        "Theophylline,1-Comp Oral,NCA Anchored + Natural Gradient,{:.4};{:.4};{:.4},{:.1},{},{}",
        theoph_ie.refined_fit.parameter_estimates[0],
        theoph_ie.refined_fit.parameter_estimates[1],
        theoph_ie.refined_fit.parameter_estimates[2],
        theoph_ie.refined_fit.fim_diagnostics.condition_number,
        theoph_ie.refined_fit.iterations,
        theoph_ie.refined_fit.converged
    ));

    // 2. Indomethacin Dataset (IV Bolus Biphasic)
    println!("\nEvaluating Indomethacin dataset (IV Bolus)...");
    let indo_path = root_dir.join("validation/ml/public_datasets/indometh/opnca_input.csv");
    let (indo_times, indo_concs, indo_dose) = if indo_path.exists() {
        let raw = read_csv(&indo_path, &CsvColumns::default())?;
        let mut t_vec = Vec::new();
        let mut c_vec = Vec::new();
        // First subject
        for (&t, &c) in raw
            .actual_time
            .iter()
            .zip(raw.concentration.iter())
            .take(11)
        {
            t_vec.push(t);
            c_vec.push(c);
        }
        (t_vec, c_vec, 25.0)
    } else {
        (
            vec![0.25, 0.5, 0.75, 1.0, 1.25, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0],
            vec![
                2.72, 1.52, 0.99, 0.78, 0.65, 0.44, 0.33, 0.23, 0.17, 0.13, 0.08,
            ],
            25.0,
        )
    };

    let t_indo = Instant::now();
    let indo_report = identify_base_model(
        &indo_times,
        &indo_concs,
        indo_dose,
        AdministrationRoute::IvBolus,
        &error_structure,
    )?;
    let indo_elapsed_ms = t_indo.elapsed().as_micros() as f64 / 1000.0;
    println!(
        "  Indomethacin: identify_base_model in {:.2} ms ({} candidates, {} obs)",
        indo_elapsed_ms,
        indo_report.ranked_candidates.len(),
        indo_times.len()
    );
    single_profile_benchmarks.push(serde_json::json!({
        "dataset": "Indomethacin",
        "route": "IV Bolus",
        "n_obs": indo_times.len(),
        "n_candidates": indo_report.ranked_candidates.len(),
        "recommended_model": format!("{}", indo_report.recommended_model),
        "elapsed_ms": indo_elapsed_ms,
    }));

    let indo_json = out_dir.join("indometh_base_model_identification.json");
    write(&indo_json, serde_json::to_string_pretty(&indo_report)?)?;
    println!("Wrote {}", indo_json.display());

    for cand in &indo_report.ranked_candidates {
        let is_rec = cand.model_type == indo_report.recommended_model;
        let bw_curv = cand
            .curvature_diagnostics
            .as_ref()
            .map(|c| format!("{:.3}", c.max_intrinsic_curvature))
            .unwrap_or_else(|| "N/A".into());

        model_comparison_rows.push(format!(
            "Indomethacin,IV Bolus,{},{},{:.2},{:.2},{:.2},{:.1},{:.1}%,{},{}",
            cand.model_type,
            cand.parameter_names.join(";"),
            cand.wrss,
            cand.aic,
            cand.gic,
            cand.fim_diagnostics.condition_number,
            cand.fim_diagnostics.max_rse_pct,
            bw_curv,
            if is_rec { "YES" } else { "NO" }
        ));
    }

    let indo_ie = provide_robust_initial_estimates(
        &indo_times,
        &indo_concs,
        indo_dose,
        ModelCandidateType::TwoCompIvBolus,
        &error_structure,
    )?;
    ie_comparison_rows.push(format!(
        "Indomethacin,2-Comp IV Bolus,NCA Residual Peeling + Natural Gradient,{:.4};{:.4};{:.4};{:.4},{:.1},{},{}",
        indo_ie.refined_fit.parameter_estimates[0],
        indo_ie.refined_fit.parameter_estimates[1],
        indo_ie.refined_fit.parameter_estimates[2],
        indo_ie.refined_fit.parameter_estimates[3],
        indo_ie.refined_fit.fim_diagnostics.condition_number,
        indo_ie.refined_fit.iterations,
        indo_ie.refined_fit.converged
    ));

    // 3. Cefamandole Dataset (IV Bolus)
    println!("\nEvaluating Cefamandole dataset (IV Bolus)...");
    let cefa_path = root_dir.join("validation/ml/public_datasets/cefamandole/opnca_input.csv");
    let (cefa_times, cefa_concs, cefa_dose) = if cefa_path.exists() {
        let raw = read_csv(&cefa_path, &CsvColumns::default())?;
        let mut t_vec = Vec::new();
        let mut c_vec = Vec::new();
        for (&t, &c) in raw
            .actual_time
            .iter()
            .zip(raw.concentration.iter())
            .take(14)
        {
            t_vec.push(t);
            c_vec.push(c);
        }
        (t_vec, c_vec, 1000.0)
    } else {
        (
            vec![
                0.08, 0.17, 0.25, 0.33, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0,
            ],
            vec![
                180.0, 140.0, 110.0, 85.0, 58.0, 38.0, 25.0, 13.0, 6.8, 3.5, 1.8, 0.5, 0.1, 0.02,
            ],
            1000.0,
        )
    };

    let t_cefa = Instant::now();
    let cefa_report = identify_base_model(
        &cefa_times,
        &cefa_concs,
        cefa_dose,
        AdministrationRoute::IvBolus,
        &error_structure,
    )?;
    let cefa_elapsed_ms = t_cefa.elapsed().as_micros() as f64 / 1000.0;
    println!(
        "  Cefamandole: identify_base_model in {:.2} ms ({} candidates, {} obs)",
        cefa_elapsed_ms,
        cefa_report.ranked_candidates.len(),
        cefa_times.len()
    );
    single_profile_benchmarks.push(serde_json::json!({
        "dataset": "Cefamandole",
        "route": "IV Bolus",
        "n_obs": cefa_times.len(),
        "n_candidates": cefa_report.ranked_candidates.len(),
        "recommended_model": format!("{}", cefa_report.recommended_model),
        "elapsed_ms": cefa_elapsed_ms,
    }));

    let cefa_json = out_dir.join("cefamandole_base_model_identification.json");
    write(&cefa_json, serde_json::to_string_pretty(&cefa_report)?)?;
    println!("Wrote {}", cefa_json.display());

    for cand in &cefa_report.ranked_candidates {
        let is_rec = cand.model_type == cefa_report.recommended_model;
        let bw_curv = cand
            .curvature_diagnostics
            .as_ref()
            .map(|c| format!("{:.3}", c.max_intrinsic_curvature))
            .unwrap_or_else(|| "N/A".into());

        model_comparison_rows.push(format!(
            "Cefamandole,IV Bolus,{},{},{:.2},{:.2},{:.2},{:.1},{:.1}%,{},{}",
            cand.model_type,
            cand.parameter_names.join(";"),
            cand.wrss,
            cand.aic,
            cand.gic,
            cand.fim_diagnostics.condition_number,
            cand.fim_diagnostics.max_rse_pct,
            bw_curv,
            if is_rec { "YES" } else { "NO" }
        ));
    }

    // 4. Multi-Profile Benchmarks across all real clinical/preclinical datasets
    println!("\n=== Running Multi-Profile Benchmarks across all real datasets ===");

    // A. Theophylline (12 subjects, Oral)
    println!("\nEvaluating Theophylline dataset (12 subjects, Oral)...");
    let theoph_multi_path = root_dir.join("validation/ml/public_datasets/theoph/opnca_input.csv");
    let theoph_multi_bm = if theoph_multi_path.exists() {
        let bm = evaluate_dataset_multiprofile(
            "Theophylline",
            "datasets::Theoph (12 subjects, single oral dose ~320 mg, 0.25–24.4 h)",
            &theoph_multi_path,
            AdministrationRoute::Oral,
            320.0,
            &error_structure,
        )?;
        let json_path = out_dir.join("theoph_multiprofile_benchmark.json");
        write(&json_path, serde_json::to_string_pretty(&bm)?)?;
        println!("Wrote {}", json_path.display());
        Some(bm)
    } else {
        None
    };

    // B. Indomethacin (6 subjects, IV Bolus)
    println!("\nEvaluating Indomethacin dataset (6 subjects, IV Bolus)...");
    let indo_multi_path = root_dir.join("validation/ml/public_datasets/indometh/opnca_input.csv");
    let indo_multi_bm = if indo_multi_path.exists() {
        let bm = evaluate_dataset_multiprofile(
            "Indomethacin",
            "datasets::Indometh (6 subjects, single IV bolus 25 mg, 0.25–8 h)",
            &indo_multi_path,
            AdministrationRoute::IvBolus,
            25.0,
            &error_structure,
        )?;
        let json_path = out_dir.join("indometh_multiprofile_benchmark.json");
        write(&json_path, serde_json::to_string_pretty(&bm)?)?;
        println!("Wrote {}", json_path.display());
        Some(bm)
    } else {
        None
    };

    // C. Cefamandole (6 subjects, IV Bolus)
    println!("\nEvaluating Cefamandole dataset (6 subjects, IV Bolus)...");
    let cefa_multi_path =
        root_dir.join("validation/ml/public_datasets/cefamandole/opnca_input.csv");
    let cefa_multi_bm = if cefa_multi_path.exists() {
        let bm = evaluate_dataset_multiprofile(
            "Cefamandole",
            "nlme::Cefamandole (6 subjects, single IV bolus 1000 mg, 0.08–8 h)",
            &cefa_multi_path,
            AdministrationRoute::IvBolus,
            1000.0,
            &error_structure,
        )?;
        let json_path = out_dir.join("cefamandole_multiprofile_benchmark.json");
        write(&json_path, serde_json::to_string_pretty(&bm)?)?;
        println!("Wrote {}", json_path.display());
        Some(bm)
    } else {
        None
    };

    // D. Warfarin (32 subjects, Oral)
    println!("\nEvaluating Warfarin dataset (32 subjects, Oral)...");
    let warf_multi_path = root_dir.join("validation/ml/public_datasets/warfarin/opnca_input.csv");
    let warf_multi_bm = if warf_multi_path.exists() {
        let bm = evaluate_dataset_multiprofile(
            "Warfarin",
            "npde::warfarin (32 subjects, single oral dose 1.5 mg/kg, 0.5–120 h)",
            &warf_multi_path,
            AdministrationRoute::Oral,
            100.0,
            &error_structure,
        )?;
        let json_path = out_dir.join("warfarin_multiprofile_benchmark.json");
        write(&json_path, serde_json::to_string_pretty(&bm)?)?;
        println!("Wrote {}", json_path.display());
        Some(bm)
    } else {
        None
    };

    // Write combined identification benchmark containing all datasets
    let mut multiprofile_summaries = Vec::new();
    for opt_bm in [
        &theoph_multi_bm,
        &indo_multi_bm,
        &cefa_multi_bm,
        &warf_multi_bm,
    ] {
        if let Some(ref bm) = opt_bm {
            multiprofile_summaries.push(serde_json::json!({
                "dataset": bm["dataset"],
                "source": bm["source"],
                "route": bm["route"],
                "n_profiles": bm["n_profiles_evaluated"],
                "total_elapsed_ms": bm["timing"]["total_elapsed_ms"],
                "mean_ms_per_profile": bm["timing"]["mean_ms_per_profile"],
                "p50_ms_per_profile": bm["timing"]["p50_ms_per_profile"],
                "p95_ms_per_profile": bm["timing"]["p95_ms_per_profile"],
                "min_ms_per_profile": bm["timing"]["min_ms_per_profile"],
                "max_ms_per_profile": bm["timing"]["max_ms_per_profile"],
                "model_spread": bm["model_spread"],
            }));
        }
    }

    let combined_benchmark = serde_json::json!({
        "schema": "identification_benchmark_v2",
        "platform": "release build, single thread, f64",
        "single_profile": single_profile_benchmarks,
        "multiprofile_datasets": multiprofile_summaries,
    });
    let combined_json = out_dir.join("identification_benchmark.json");
    write(
        &combined_json,
        serde_json::to_string_pretty(&combined_benchmark)?,
    )?;
    println!("Wrote {}", combined_json.display());

    // 5. Multi-Mechanism Neural-ODE Synthetic Corpus
    println!("\nEvaluating Neural-ODE Synthetic Corpus across all mechanisms...");
    let corpus_config = SyntheticCorpusConfig {
        profiles: 96,
        samples_per_profile: 16,
        seed: 20_260_829,
        ..Default::default()
    };
    let corpus = generate_synthetic_corpus(&corpus_config)?;
    let corpus_report = evaluate_corpus_fim_analysis(&corpus)?;

    let corpus_json = out_dir.join("corpus_fim_evaluation_report.json");
    write(&corpus_json, serde_json::to_string_pretty(&corpus_report)?)?;
    println!("Wrote {}", corpus_json.display());

    // 6. Write CSV comparison tables
    let csv_header = "Dataset,Route,CandidateModel,Parameters,WRSS,AIC,GIC,ConditionNumber,MaxRsePct,IntrinsicCurvature,Recommended\n";
    let csv_content = format!("{}{}\n", csv_header, model_comparison_rows.join("\n"));
    let csv_path = out_dir.join("fim_model_comparison_table.csv");
    write(&csv_path, csv_content)?;
    println!("Wrote {}", csv_path.display());

    let ie_header = "Dataset,TargetModel,Method,Parameters,ConditionNumber,Iterations,Converged\n";
    let ie_content = format!("{}{}\n", ie_header, ie_comparison_rows.join("\n"));
    let ie_path = out_dir.join("robust_initial_estimates_comparison.csv");
    write(&ie_path, ie_content)?;
    println!("Wrote {}", ie_path.display());

    println!("\n=== All FIM Validation Artifacts Generated Successfully ===");
    Ok(())
}

fn evaluate_dataset_multiprofile(
    dataset_name: &str,
    source_description: &str,
    csv_path: &std::path::Path,
    route: AdministrationRoute,
    default_dose: f64,
    error_structure: &ResidualErrorStructure,
) -> Result<serde_json::Value, Box<dyn std::error::Error>> {
    let raw = read_csv(csv_path, &CsvColumns::default())?;

    let n_total = raw.actual_time.len();
    let mut subjects: HashMap<String, (Vec<f64>, Vec<f64>, f64)> = HashMap::new();
    for i in 0..n_total {
        let pid = raw.ids[i].clone();
        let mut dose = raw.dose[i];
        if dose <= 0.0 {
            dose = default_dose;
        }
        let entry = subjects
            .entry(pid)
            .or_insert_with(|| (Vec::new(), Vec::new(), dose));
        entry.0.push(raw.actual_time[i]);
        entry.1.push(raw.concentration[i]);
    }

    let mut subject_list: Vec<(String, Vec<f64>, Vec<f64>, f64)> = subjects
        .into_iter()
        .map(|(k, (t, c, d))| (k, t, c, d))
        .collect();
    // Natural / numeric sort on subject id
    subject_list.sort_by(|a, b| {
        let num_a =
            a.0.split('-')
                .last()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(0);
        let num_b =
            b.0.split('-')
                .last()
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(0);
        num_a.cmp(&num_b).then_with(|| a.0.cmp(&b.0))
    });

    let mut profile_results = Vec::new();
    let mut model_counts: HashMap<String, usize> = HashMap::new();
    let mut elapsed_ms_per_profile: Vec<f64> = Vec::new();
    let batch_start = Instant::now();

    for (pid, times, concs, dose) in &subject_list {
        let (filt_t, filt_c): (Vec<f64>, Vec<f64>) = times
            .iter()
            .zip(concs.iter())
            .filter(|(&t, &c)| (route == AdministrationRoute::IvBolus || t > 0.0) && c >= 0.0)
            .map(|(&t, &c)| (t, c))
            .unzip();
        if filt_t.len() < 3 {
            continue;
        }
        let t0 = Instant::now();
        let result = identify_base_model(&filt_t, &filt_c, *dose, route, error_structure);
        let elapsed_us = t0.elapsed().as_micros() as f64 / 1000.0;
        elapsed_ms_per_profile.push(elapsed_us);

        if let Ok(report) = result {
            let rec = format!("{}", report.recommended_model);
            *model_counts.entry(rec.clone()).or_insert(0) += 1;

            let t_max = filt_t.iter().cloned().fold(0.0_f64, f64::max);
            let n_dense = 50usize;
            let fitted_times: Vec<f64> = (0..n_dense)
                .map(|i| t_max * (i as f64) / (n_dense as f64 - 1.0).max(1.0))
                .collect();
            let fitted_concs: Vec<f64> = report
                .recommended_fit
                .model
                .evaluate_concentrations_and_jacobians(&fitted_times)
                .map(|(c, _)| c)
                .unwrap_or_else(|_| vec![0.0; n_dense]);

            profile_results.push(serde_json::json!({
                "profile_id": pid,
                "recommended_model": rec,
                "wrss": report.recommended_fit.wrss,
                "aic": report.recommended_fit.aic,
                "gic": report.recommended_fit.gic,
                "condition_number": report.recommended_fit.fim_diagnostics.condition_number,
                "max_rse_pct": report.recommended_fit.fim_diagnostics.max_rse_pct,
                "elapsed_ms": elapsed_us,
                "n_obs": filt_t.len(),
                "converged": report.recommended_fit.converged,
                "obs_times": filt_t,
                "obs_concs": filt_c,
                "fitted_times": fitted_times,
                "fitted_concs": fitted_concs,
                "parameter_estimates": report.recommended_fit.parameter_estimates,
                "parameter_names": report.recommended_fit.parameter_names,
            }));
        }
    }

    let total_elapsed_ms = batch_start.elapsed().as_millis() as f64;
    let n_profiles = elapsed_ms_per_profile.len() as f64;
    let mean_ms = elapsed_ms_per_profile.iter().sum::<f64>() / n_profiles.max(1.0);
    let min_ms = elapsed_ms_per_profile
        .iter()
        .cloned()
        .fold(f64::INFINITY, f64::min);
    let max_ms = elapsed_ms_per_profile
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max);
    let mut sorted_ms = elapsed_ms_per_profile.clone();
    sorted_ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let p50_ms = if sorted_ms.is_empty() {
        0.0
    } else {
        sorted_ms[sorted_ms.len() / 2]
    };
    let p95_idx = ((sorted_ms.len() as f64 * 0.95) as usize).min(sorted_ms.len().saturating_sub(1));
    let p95_ms = if sorted_ms.is_empty() {
        0.0
    } else {
        sorted_ms[p95_idx]
    };

    println!(
        "  {}: {} profiles evaluated in {:.1} ms total ({:.2} ms/profile mean, p50={:.2}, p95={:.2})",
        dataset_name,
        profile_results.len(),
        total_elapsed_ms,
        mean_ms,
        p50_ms,
        p95_ms
    );
    println!("  Model spread: {:?}", model_counts);

    Ok(serde_json::json!({
        "dataset": dataset_name,
        "source": source_description,
        "route": format!("{:?}", route),
        "n_profiles_evaluated": profile_results.len(),
        "timing": {
            "total_elapsed_ms": total_elapsed_ms,
            "mean_ms_per_profile": mean_ms,
            "min_ms_per_profile": min_ms,
            "p50_ms_per_profile": p50_ms,
            "p95_ms_per_profile": p95_ms,
            "max_ms_per_profile": max_ms,
        },
        "model_spread": model_counts,
        "profiles": profile_results,
    }))
}
