"""
Comprehensive improvement report generator.
Compares baseline vs enhanced model performance across multiple metrics.
"""

import json
import os
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


class ImprovementReportGenerator:
    """Generates comprehensive reports comparing model improvements."""

    def __init__(self, output_dir):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        self.results = {
            "models": {},
            "baseline_metrics": {},
            "enhanced_metrics": {},
            "feature_importance": {},
            "uncertainty_analysis": {},
            "spatial_analysis": {},
            "regularization_results": {},
        }

    def add_model_result(self, model_name, metrics, config_info=None):
        """Add a model's results to the report."""
        self.results["models"][model_name] = {
            "metrics": metrics,
            "config": config_info or {},
            "timestamp": datetime.now().isoformat(),
        }

    def set_baseline(self, baseline_results):
        """Set baseline (original approach) results for comparison."""
        self.results["baseline_metrics"] = baseline_results

    def set_enhanced(self, enhanced_results):
        """Set enhanced (new approach) results."""
        self.results["enhanced_metrics"] = enhanced_results

    def add_spatial_analysis(self, spatial_results):
        """Add spatial cross-validation results."""
        self.results["spatial_analysis"] = spatial_results

    def add_uncertainty_analysis(self, uncertainty_results):
        """Add uncertainty quantification results."""
        self.results["uncertainty_analysis"] = uncertainty_results

    def add_regularization_results(self, reg_results):
        """Add regularization comparison results."""
        self.results["regularization_results"] = reg_results

    def generate_summary_table(self):
        """Generate a summary table comparing all models."""
        rows = []

        for model_name, result in self.results["models"].items():
            metrics = result["metrics"]
            row = {
                "Model": model_name,
                "MAE_Lat_deg": metrics.get("mae_lat", metrics.get("MAE_Lat", 0)),
                "MAE_Lon_deg": metrics.get("mae_lon", metrics.get("MAE_Lon", 0)),
                "R2_Lat": metrics.get("r2_lat", metrics.get("R2_Lat", 0)),
                "R2_Lon": metrics.get("r2_lon", metrics.get("R2_Lon", 0)),
                "MAE_km": metrics.get("mae_km", 0),
                "MedianAE_km": metrics.get("MedianAE_km", 0),
                "MaxAE_km": metrics.get("MaxAE_km", 0),
            }

            if "mae_lat_std" in metrics:
                row["MAE_Lat_std"] = metrics["mae_lat_std"]
                row["MAE_Lon_std"] = metrics["mae_lon_std"]
                row["R2_Lat_std"] = metrics["r2_lat_std"]
                row["R2_Lon_std"] = metrics["r2_lon_std"]
                row["MAE_km_std"] = metrics.get("mae_km_std", 0)

            rows.append(row)

        df = pd.DataFrame(rows)
        return df

    def generate_comparison_plot(self, filename="model_comparison.png"):
        """Generate comparison plots for all models."""
        df = self.generate_summary_table()

        if df.empty:
            return None

        models = df["Model"].tolist()
        x = np.arange(len(models))
        width = 0.35

        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle("Roman Cities Model Performance Comparison", fontsize=14, fontweight="bold")

        colors = plt.cm.Set2(np.linspace(0, 1, len(models)))

        if "MAE_km" in df.columns:
            bars = axes[0, 0].bar(x, df["MAE_km"].values, color=colors)
            axes[0, 0].set_title("Mean Absolute Error (km)")
            axes[0, 0].set_xticks(x)
            axes[0, 0].set_xticklabels(models, rotation=45, ha="right")
            axes[0, 0].grid(axis="y", alpha=0.3)

            if "MAE_km_std" in df.columns:
                axes[0, 0].errorbar(x, df["MAE_km"].values, yerr=df["MAE_km_std"].values,
                                    fmt="none", color="black", capsize=5)

        if "R2_Lat" in df.columns:
            axes[0, 1].bar(x, df["R2_Lat"].values, color=colors)
            axes[0, 1].set_title("R-squared (Latitude)")
            axes[0, 1].set_xticks(x)
            axes[0, 1].set_xticklabels(models, rotation=45, ha="right")
            axes[0, 1].set_ylim(0, 1.05)
            axes[0, 1].grid(axis="y", alpha=0.3)

        if "R2_Lon" in df.columns:
            axes[0, 2].bar(x, df["R2_Lon"].values, color=colors)
            axes[0, 2].set_title("R-squared (Longitude)")
            axes[0, 2].set_xticks(x)
            axes[0, 2].set_xticklabels(models, rotation=45, ha="right")
            axes[0, 2].set_ylim(0, 1.05)
            axes[0, 2].grid(axis="y", alpha=0.3)

        if "MAE_Lat_deg" in df.columns:
            axes[1, 0].bar(x, df["MAE_Lat_deg"].values, color=colors)
            axes[1, 0].set_title("MAE Latitude (degrees)")
            axes[1, 0].set_xticks(x)
            axes[1, 0].set_xticklabels(models, rotation=45, ha="right")
            axes[1, 0].grid(axis="y", alpha=0.3)

        if "MAE_Lon_deg" in df.columns:
            axes[1, 1].bar(x, df["MAE_Lon_deg"].values, color=colors)
            axes[1, 1].set_title("MAE Longitude (degrees)")
            axes[1, 1].set_xticks(x)
            axes[1, 1].set_xticklabels(models, rotation=45, ha="right")
            axes[1, 1].grid(axis="y", alpha=0.3)

        if "MedianAE_km" in df.columns:
            axes[1, 2].bar(x, df["MedianAE_km"].values, color=colors)
            axes[1, 2].set_title("Median Absolute Error (km)")
            axes[1, 2].set_xticks(x)
            axes[1, 2].set_xticklabels(models, rotation=45, ha="right")
            axes[1, 2].grid(axis="y", alpha=0.3)

        plt.tight_layout()
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.close()

        return path

    def generate_uncertainty_plot(self, uncertainty_data, filename="gpr_uncertainty.png"):
        """Generate GPR uncertainty calibration plot."""
        if not uncertainty_data:
            return None

        fig, axes = plt.subplots(1, 2, figsize=(14, 6))

        if "lat_coverage" in uncertainty_data:
            levels = uncertainty_data.get("confidence_levels", [])
            lat_coverages = uncertainty_data.get("lat_coverage", [])
            lon_coverages = uncertainty_data.get("lon_coverage", [])

            axes[0].plot(levels, lat_coverages, "bo-", label="Latitude", markersize=8)
            axes[0].plot(levels, lon_coverages, "ro-", label="Longitude", markersize=8)
            axes[0].plot(levels, levels, "k--", label="Perfect calibration")
            axes[0].set_xlabel("Confidence Level")
            axes[0].set_ylabel("Empirical Coverage")
            axes[0].set_title("GPR Uncertainty Calibration")
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)

        if "lat_mean_std" in uncertainty_data:
            axes[1].bar(["Latitude", "Longitude"],
                       [uncertainty_data.get("lat_mean_std", 0),
                        uncertainty_data.get("lon_mean_std", 0)],
                       color=["blue", "red"], alpha=0.7)
            axes[1].set_ylabel("Mean Predicted Std (degrees)")
            axes[1].set_title("Average GPR Uncertainty")
            axes[1].grid(True, alpha=0.3, axis="y")

        plt.tight_layout()
        path = os.path.join(self.output_dir, filename)
        plt.savefig(path, dpi=300, bbox_inches="tight")
        plt.close()

        return path

    def generate_text_report(self):
        """Generate a comprehensive text report."""
        lines = []
        lines.append("=" * 80)
        lines.append("ROMAN CITIES COORDINATE TRANSFORMATION - IMPROVEMENT REPORT")
        lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("=" * 80)
        lines.append("")

        lines.append("1. MODEL PERFORMANCE SUMMARY")
        lines.append("-" * 40)

        df = self.generate_summary_table()
        if not df.empty:
            lines.append(df.to_string(index=False))
            lines.append("")

        lines.append("2. KEY FINDINGS")
        lines.append("-" * 40)

        if df.empty:
            lines.append("No results to analyze.")
            return "\n".join(lines)

        best_km = df.loc[df["MAE_km"].idxmin()]
        lines.append(f"Best overall model (lowest MAE_km): {best_km['Model']} ({best_km['MAE_km']:.2f} km)")

        if "MAE_km_std" in df.columns:
            most_stable = df.loc[df["MAE_km_std"].idxmin()]
            lines.append(f"Most stable model (lowest std): {most_stable['Model']} (std={most_stable['MAE_km_std']:.2f} km)")

        if "R2_Lat" in df.columns and "R2_Lon" in df.columns:
            best_combined = df.loc[(df["R2_Lat"] + df["R2_Lon"]).idxmax()]
            lines.append(f"Best combined R-squared: {best_combined['Model']} (lat={best_combined['R2_Lat']:.3f}, lon={best_combined['R2_Lon']:.3f})")

        lines.append("")

        baseline = self.results.get("baseline_metrics", {})
        enhanced = self.results.get("enhanced_metrics", {})

        if baseline and enhanced:
            lines.append("3. IMPROVEMENT ANALYSIS (Baseline vs Enhanced)")
            lines.append("-" * 40)

            for model_name in enhanced:
                if model_name not in baseline:
                    continue

                b = baseline[model_name]
                e = enhanced[model_name]

                b_km = b.get("mae_km", b.get("MAE_km", 0))
                e_km = e.get("mae_km", e.get("MAE_km", 0))

                if b_km > 0:
                    improvement = (b_km - e_km) / b_km * 100
                    lines.append(f"  {model_name}: {b_km:.2f} -> {e_km:.2f} km ({improvement:+.1f}% improvement)")

            lines.append("")

        spatial = self.results.get("spatial_analysis", {})
        if spatial:
            lines.append("4. SPATIAL CROSS-VALIDATION RESULTS")
            lines.append("-" * 40)

            for model_name, regions in spatial.items():
                lines.append(f"  {model_name}:")
                if isinstance(regions, dict):
                    for region, metrics in regions.items():
                        km = metrics.get("MAE_km", 0)
                        lines.append(f"    {region}: MAE={km:.2f} km")
                lines.append("")

        uncertainty = self.results.get("uncertainty_analysis", {})
        if uncertainty:
            lines.append("5. UNCERTAINTY QUANTIFICATION (GPR)")
            lines.append("-" * 40)

            for model_name, info in uncertainty.items():
                lines.append(f"  {model_name}:")
                if "mean_std_lat" in info:
                    lines.append(f"    Mean latitude uncertainty: {info['mean_std_lat']:.2f} km")
                    lines.append(f"    Mean longitude uncertainty: {info['mean_std_lon']:.2f} km")
                    lines.append(f"    Coverage 95% CI: {info.get('coverage_95', 0):.1%}")
                lines.append("")

        reg_results = self.results.get("regularization_results", {})
        if reg_results:
            lines.append("6. REGULARIZATION EFFECTS")
            lines.append("-" * 40)

            for model_name, results in reg_results.items():
                lines.append(f"  {model_name}:")
                if "comparison" in results:
                    for config, metrics in results["comparison"].items():
                        km = metrics.get("MAE_km", 0)
                        lines.append(f"    {config}: MAE_km={km:.2f}")
                lines.append("")

        lines.append("7. RECOMMENDATIONS")
        lines.append("-" * 40)
        lines.append("- Use the model with lowest MAE_km for archaeological site prediction")
        lines.append("- Report uncertainty estimates (95% CI) for all predictions")
        lines.append("- Validate spatial generalization using region-based cross-validation")
        lines.append("- Use Ridge-regularized polynomials/splines when engineering features")
        lines.append("- Consider ensemble methods for improved robustness")
        lines.append("- Integrate real SRTM elevation and Roman road network data")
        lines.append("")
        lines.append("=" * 80)

        report = "\n".join(lines)

        report_path = os.path.join(self.output_dir, "improvement_report.txt")
        with open(report_path, "w") as f:
            f.write(report)

        return report

    def generate_json_report(self):
        """Save all results as JSON for programmatic access."""
        path = os.path.join(self.output_dir, "improvement_report.json")
        with open(path, "w") as f:
            json.dump(self.results, f, indent=2, default=str)
        return path

    def generate_all(self):
        """Generate all report formats."""
        text_report = self.generate_text_report()
        comparison_plot = self.generate_comparison_plot()

        uncertainty = self.results.get("uncertainty_analysis", {})
        uncertainty_plot = None
        if uncertainty:
            uncertainty_plot = self.generate_uncertainty_plot(uncertainty)

        json_path = self.generate_json_report()

        print(f"\nReports generated:")
        print(f"  Text: {os.path.join(self.output_dir, 'improvement_report.txt')}")
        print(f"  Comparison: {comparison_plot}")
        if uncertainty_plot:
            print(f"  Uncertainty: {uncertainty_plot}")
        print(f"  JSON: {json_path}")

        return {
            "text": os.path.join(self.output_dir, "improvement_report.txt"),
            "plot": comparison_plot,
            "uncertainty": uncertainty_plot,
            "json": json_path,
        }
