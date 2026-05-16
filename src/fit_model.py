"""
Roman Cities Analysis - Main entry point.
Runs comprehensive analysis with baseline and enhanced configurations.
"""

import copy
import os
import time

from .analysis_pipeline import AnalysisPipeline
from .config import DEFAULT_CONFIG
from .report_generator import ImprovementReportGenerator


def run_model_analysis(input_file, output_dir):
    """Run complete model analysis pipeline."""
    pipeline = AnalysisPipeline(DEFAULT_CONFIG)
    return pipeline.run_analysis(input_file, output_dir)


def run_batch_analysis(datasets=None):
    """Run analysis on multiple datasets."""
    pipeline = AnalysisPipeline(DEFAULT_CONFIG)
    return pipeline.run_batch_analysis(datasets)


def run_comparative_analysis(input_file=None, output_dir=None, use_folds=True):
    """
    Run comprehensive comparative analysis:
    1. Baseline: Original features (only Ptolemaic coords)
    2. Enhanced: Engineered features + new models (GPR, Ptolemaic Affine, Ensemble)

    Returns ImprovementReportGenerator with all results.
    """
    config = copy.deepcopy(DEFAULT_CONFIG)

    if input_file is None:
        input_file = list(config.input_files.values())[0]

    if output_dir is None:
        output_dir = "outs/comparative_analysis"

    os.makedirs(output_dir, exist_ok=True)
    report_gen = ImprovementReportGenerator(output_dir)

    all_metrics = {}

    if use_folds:
        print("\n" + "=" * 60)
        print("COMPARATIVE ANALYSIS - K-FOLD CROSS-VALIDATION")
        print("=" * 60)

        baseline_config = copy.deepcopy(config)
        baseline_config.features.use_coast_distance = False
        baseline_config.features.use_intercity_distances = False
        baseline_config.features.use_elevation = False

        baseline_models = {
            "1st Degree Polynomial": baseline_config.models["1st Degree Polynomial"],
            "2nd Degree Polynomial": baseline_config.models["2nd Degree Polynomial"],
            "Spline": baseline_config.models["Spline"],
            "Random Forest": baseline_config.models["Random Forest"],
            "XGBoost": baseline_config.models["XGBoost"],
            "Neural Network": baseline_config.models["Neural Network"],
        }
        baseline_config.models = baseline_models

        enhanced_config = copy.deepcopy(config)
        enhanced_config.features.use_coast_distance = True
        enhanced_config.features.use_intercity_distances = False

        pipeline_baseline = AnalysisPipeline(baseline_config)

        start_time = time.time()
        baseline_report, baseline_metrics = pipeline_baseline.run_analysis(
            input_file, f"{output_dir}/baseline", use_folds=True,
        )
        baseline_time = time.time() - start_time
        print(f"\nBaseline analysis completed in {baseline_time:.1f}s")

        enhanced_config.confident_learning.enabled = True

        pipeline_enhanced = AnalysisPipeline(enhanced_config)

        start_time = time.time()
        enhanced_report, enhanced_metrics = pipeline_enhanced.run_analysis(
            input_file, f"{output_dir}/enhanced", use_folds=True,
        )
        enhanced_time = time.time() - start_time
        print(f"\nEnhanced analysis completed in {enhanced_time:.1f}s")

        report_gen.set_baseline(baseline_metrics)
        report_gen.set_enhanced(enhanced_metrics)

        for model_name, metrics in baseline_metrics.items():
            report_gen.add_model_result(f"baseline_{model_name}", metrics, {"config": "baseline"})

        for model_name, metrics in enhanced_metrics.items():
            report_gen.add_model_result(f"enhanced_{model_name}", metrics, {"config": "enhanced"})

    else:
        print("\n" + "=" * 60)
        print("COMPARATIVE ANALYSIS - STANDARD (FULL DATASET)")
        print("=" * 60)

        baseline_config = copy.deepcopy(config)
        baseline_config.features.use_coast_distance = False
        baseline_config.features.use_intercity_distances = False
        baseline_config.features.use_elevation = False

        pipeline_baseline = AnalysisPipeline(baseline_config)

        baseline_report, baseline_metrics = pipeline_baseline.run_analysis(
            input_file, f"{output_dir}/baseline", use_folds=False,
        )

        enhanced_config = copy.deepcopy(config)
        enhanced_config.features.use_coast_distance = True
        enhanced_config.features.use_intercity_distances = False
        enhanced_config.confident_learning.enabled = True

        pipeline_enhanced = AnalysisPipeline(enhanced_config)
        enhanced_report, enhanced_metrics = pipeline_enhanced.run_analysis(
            input_file, f"{output_dir}/enhanced", use_folds=False,
        )

        report_gen.set_baseline(baseline_metrics)
        report_gen.set_enhanced(enhanced_metrics)

        for model_name, metrics in baseline_metrics.items():
            report_gen.add_model_result(f"baseline_{model_name}", metrics, {"config": "baseline"})

        for model_name, metrics in enhanced_metrics.items():
            report_gen.add_model_result(f"enhanced_{model_name}", metrics, {"config": "enhanced"})

    reports = {
        "baseline": baseline_report,
        "enhanced": enhanced_report,
    }

    print(f"\n{'=' * 60}")
    print("ANALYSIS COMPLETE")
    print(f"{'=' * 60}")

    report_paths = report_gen.generate_all()
    reports["improvement"] = report_paths

    return reports


def run_dual_analysis(datasets=None, use_kfold=True):
    """Run analysis using k-fold cross-validation by default."""
    import copy

    from .config import AnalysisConfig, ConfidentLearningConfig

    results = {}

    if use_kfold:
        print("=" * 60)
        print("RUNNING K-FOLD CROSS-VALIDATION ANALYSIS")
        print("=" * 60)

        kfold_config = copy.deepcopy(DEFAULT_CONFIG)
        kfold_config.confident_learning.enabled = True
        kfold_config.confident_learning.cv_folds = 5

        if datasets is None:
            datasets = kfold_config.input_files

        kfold_datasets = {}
        for name, filepath in datasets.items():
            kfold_datasets[name + "_kfold"] = filepath

        pipeline_kfold = AnalysisPipeline(kfold_config)

        kfold_results = {}
        for dataset_name, input_file in kfold_datasets.items():
            output_dir = f"outs/{dataset_name}"
            try:
                print(f"\nProcessing {dataset_name}...")
                report_path = pipeline_kfold.run_analysis(input_file, output_dir, use_folds=True)
                kfold_results[dataset_name] = report_path
            except Exception as e:
                import traceback
                print(f"Error processing {dataset_name}: {e}")
                traceback.print_exc()
                kfold_results[dataset_name] = None

        results["kfold"] = kfold_results

        print("\n" + "=" * 60)
        print("K-FOLD ANALYSIS COMPLETE")
        print("=" * 60)

    return results


if __name__ == "__main__":
    print("Running Roman Cities Comparative Analysis...")
    print("=" * 50)

    reports = run_comparative_analysis()

    print("\nAnalysis Summary:")
    print("=" * 50)
    for key, path in reports.items():
        if isinstance(path, dict):
            for subkey, subpath in path.items():
                if subpath:
                    print(f"  {key}/{subkey}: {subpath}")
        elif path:
            print(f"  {key}: {path}")

    print("\nAnalysis complete!")
