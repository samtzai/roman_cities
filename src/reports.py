import os
from datetime import datetime

import matplotlib.pyplot as plt
from reportlab.lib.colors import black, blue, darkblue, grey, red
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas
from reportlab.platypus import (Image, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents


def create_header_footer(canvas, doc):
    """Add header and footer to each page"""
    canvas.saveState()
    
    # Header
    canvas.setFont('Helvetica-Bold', 10)
    canvas.drawString(50, letter[1] - 30, "Roman Cities Coordinate Transformation Analysis")
    canvas.setFont('Helvetica', 8)
    canvas.drawRightString(letter[0] - 50, letter[1] - 30, f"Generated: {datetime.now().strftime('%Y-%m-%d')}")
    
    # Draw header line
    canvas.setStrokeColor(grey)
    canvas.line(50, letter[1] - 40, letter[0] - 50, letter[1] - 40)
    
    # Footer
    canvas.setFont('Helvetica', 8)
    canvas.drawCentredString(letter[0]/2, 30, f"Page {doc.page}")
    
    # Draw footer line
    canvas.line(50, 50, letter[0] - 50, 50)
    
    canvas.restoreState()


def wrap_text(text, max_width, font_size, font_name="Helvetica"):
    """
    Wraps text to fit within a specified width.

    Args:
        text (str): The text to wrap.
        max_width (int): The maximum width in points.
        font_size (int): The font size in points.
        font_name (str): The font name.

    Returns:
        list: A list of wrapped lines.
    """
    from reportlab.pdfbase.pdfmetrics import stringWidth

    words = text.split()
    lines = []
    current_line = []

    for word in words:
        test_line = " ".join(current_line + [word])
        line_width = stringWidth(test_line, font_name, font_size)
        if line_width <= max_width:
            current_line.append(word)
        else:
            lines.append(" ".join(current_line))
            current_line = [word]

    if current_line:
        lines.append(" ".join(current_line))

    return lines


def generate_pdf_report(
    output_dir,
    report_filename="model_results_report.pdf",
    regression_plots=None,
    map_plots=None,
    grid_plots=None,
    error_heatmaps=None,
    error_vectors=None,
    mae_r2_scores=None,
    confident_learning_info=None,
):
    """
    Generates a comprehensive PDF report summarizing the results of the coordinate transformation models.

    Args:
        output_dir (str): Directory where the report will be saved.
        report_filename (str): Name of the PDF report file.
        regression_plots (dict): Dictionary containing paths to regression plots for each model.
        map_plots (dict): Dictionary containing paths to map plots for each model.
        grid_plots (dict): Dictionary containing paths to grid plots for each model.
        error_heatmaps (dict): Dictionary containing paths to error heatmap plots for each model.
        error_vectors (dict): Dictionary containing paths to error vector plots for each model.
        mae_r2_scores (dict): Dictionary containing MAE and R² scores for each model.
        confident_learning_info (dict): Dictionary containing confident learning filtering information for each model.

    Returns:
        str: Path to the generated PDF report.
    """
    # Ensure the output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    # Path to save the PDF report
    report_path = os.path.join(output_dir, report_filename)
    
    # Create document with better styling
    doc = SimpleDocTemplate(
        report_path,
        pagesize=letter,
        rightMargin=50,
        leftMargin=50,
        topMargin=70,
        bottomMargin=70,
    )
    
    # Get styles and create custom ones
    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=20,
        spaceAfter=30,
        alignment=1,  # Center alignment
        textColor=darkblue,
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=14,
        spaceAfter=12,
        spaceBefore=20,
        textColor=darkblue,
    )
    
    subheading_style = ParagraphStyle(
        'CustomSubHeading',
        parent=styles['Heading3'],
        fontSize=12,
        spaceAfter=8,
        spaceBefore=12,
        textColor=black,
    )
    
    # Story (content) container
    story = []
    
    # Title page
    story.append(Paragraph("Roman Cities Coordinate Transformation Analysis", title_style))
    story.append(Spacer(1, 20))
    story.append(Paragraph(f"Report Generated: {datetime.now().strftime('%B %d, %Y')}", styles['Normal']))
    story.append(Spacer(1, 40))
    
    # Executive Summary
    story.append(Paragraph("Executive Summary", heading_style))
    
    executive_summary = """
    This report presents a comprehensive analysis of coordinate transformation models for ancient Roman cities. 
    The study evaluates multiple machine learning approaches to map Ptolemaic coordinates to modern geographical 
    coordinates, enabling accurate identification and preservation of Roman archaeological sites. 
    
    Key findings include performance comparisons across different model architectures, spatial accuracy assessments, 
    and recommendations for optimal coordinate transformation methodologies.
    """
    
    story.append(Paragraph(executive_summary, styles['Normal']))
    story.append(Spacer(1, 20))
    
    # Methodology section
    story.append(Paragraph("Methodology", heading_style))
    
    methodology_text = """
    Roman cities and roads, once correctly identified, can be appropriately conserved, ensuring the preservation 
    of invaluable historical and cultural heritage. The correct identification of Roman transport routes will also 
    vindicate the accuracy of recent studies on the network of Roman transport infrastructure, shedding light on 
    its connectivity, functionality, and impact on ancient societies.
    
    With this aim in mind, this project presents a set of methods to estimate the modern locations of ancient Roman cities. 
    These methods rely on regression models that map ancient Ptolemaic coordinates of cities to their modern counterparts, 
    using already known Roman cities as reference points. This approach not only aids in the conservation of Roman cities 
    and roads but also provides researchers with a powerful tool to estimate the locations of unknown cities, further 
    enriching our understanding of Roman history.
    """
    
    story.append(Paragraph(methodology_text, styles['Normal']))
    story.append(Spacer(1, 20))
    
    # Performance Summary Table
    if mae_r2_scores:
        story.append(Paragraph("Model Performance Summary", heading_style))
        
        # Create performance table
        table_data = [['Model', 'Latitude MAE', 'Latitude R²', 'Longitude MAE', 'Longitude R²']]
        
        for model_name, scores in mae_r2_scores.items():
            # Handle both uppercase (MAE_Lat) and lowercase (mae_lat) key formats
            mae_lat = scores.get('MAE_Lat', scores.get('mae_lat', 0))
            r2_lat = scores.get('R2_Lat', scores.get('r2_lat', 0))
            mae_lon = scores.get('MAE_Lon', scores.get('mae_lon', 0))
            r2_lon = scores.get('R2_Lon', scores.get('r2_lon', 0))
            
            # Include standard deviations if available (from k-fold analysis)
            mae_lat_std = scores.get('mae_lat_std', None)
            r2_lat_std = scores.get('r2_lat_std', None)
            mae_lon_std = scores.get('mae_lon_std', None)
            r2_lon_std = scores.get('r2_lon_std', None)
            
            # Format with std if available
            if mae_lat_std is not None:
                mae_lat_str = f"{mae_lat:.3f} ± {mae_lat_std:.3f}"
                r2_lat_str = f"{r2_lat:.3f} ± {r2_lat_std:.3f}"
                mae_lon_str = f"{mae_lon:.3f} ± {mae_lon_std:.3f}"
                r2_lon_str = f"{r2_lon:.3f} ± {r2_lon_std:.3f}"
            else:
                mae_lat_str = f"{mae_lat:.3f}"
                r2_lat_str = f"{r2_lat:.3f}"
                mae_lon_str = f"{mae_lon:.3f}"
                r2_lon_str = f"{r2_lon:.3f}"
            
            table_data.append([
                model_name,
                mae_lat_str,
                r2_lat_str,
                mae_lon_str,
                r2_lon_str
            ])
        
        table = Table(table_data, colWidths=[2*inch, 1.2*inch, 1.2*inch, 1.2*inch, 1.2*inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), black),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 1), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), (0.95, 0.95, 0.95)),
            ('GRID', (0, 0), (-1, -1), 1, black),
        ]))
        
        story.append(table)
        story.append(Spacer(1, 20))
    
    # Generate metrics comparison plot first
    metrics_plot_path = None
    if mae_r2_scores:
        metrics_plot_path = _generate_enhanced_metrics_plot(output_dir, mae_r2_scores)
        
        if metrics_plot_path and os.path.exists(metrics_plot_path):
            story.append(Paragraph("Performance Comparison", heading_style))
            
            # Add the metrics plot
            img = Image(metrics_plot_path, width=6*inch, height=4.5*inch)
            story.append(img)
            story.append(Paragraph("<i>Figure 1: Model performance comparison across latitude and longitude predictions</i>", styles['Normal']))
            story.append(Spacer(1, 20))
    
    # Model-specific results
    if regression_plots:
        story.append(Paragraph("Detailed Model Results", heading_style))
        
        for model_name in regression_plots.keys():
            story.append(Paragraph(f"Model: {model_name}", subheading_style))
            
            # Model performance text
            if mae_r2_scores and model_name in mae_r2_scores:
                scores = mae_r2_scores[model_name]
                # Handle both key formats
                mae_lat = scores.get('MAE_Lat', scores.get('mae_lat', 0))
                r2_lat = scores.get('R2_Lat', scores.get('r2_lat', 0))
                mae_lon = scores.get('MAE_Lon', scores.get('mae_lon', 0))
                r2_lon = scores.get('R2_Lon', scores.get('r2_lon', 0))
                
                # Check if std is available (k-fold results)
                mae_lat_std = scores.get('mae_lat_std', None)
                r2_lat_std = scores.get('r2_lat_std', None)
                mae_lon_std = scores.get('mae_lon_std', None)
                r2_lon_std = scores.get('r2_lon_std', None)
                
                if mae_lat_std is not None:
                    performance_text = f"""
                    <b>Performance Metrics (Mean ± Std across folds):</b><br/>
                    • Latitude - MAE: {mae_lat:.3f} ± {mae_lat_std:.3f}, R²: {r2_lat:.3f} ± {r2_lat_std:.3f}<br/>
                    • Longitude - MAE: {mae_lon:.3f} ± {mae_lon_std:.3f}, R²: {r2_lon:.3f} ± {r2_lon_std:.3f}
                    """
                else:
                    performance_text = f"""
                    <b>Performance Metrics:</b><br/>
                    • Latitude - MAE: {mae_lat:.3f}, R²: {r2_lat:.3f}<br/>
                    • Longitude - MAE: {mae_lon:.3f}, R²: {r2_lon:.3f}
                    """
                story.append(Paragraph(performance_text, styles['Normal']))
                story.append(Spacer(1, 10))
            
            # Add confident learning information if available
            if confident_learning_info and model_name in confident_learning_info:
                cl_info = confident_learning_info[model_name]
                
                # Check if this is aggregated k-fold data (has _std keys) or single-run data
                is_kfold = 'total_removal_percentage_std' in cl_info
                
                if is_kfold:
                    # K-fold aggregated results
                    cl_text = f"""
                    <b>Confident Learning Data Filtering (Aggregated across folds):</b><br/>
                    • Outliers removed: {cl_info['total_removed_count']} ± {cl_info['total_removed_count_std']:.1f} cities<br/>
                    • Removal percentage: {cl_info['total_removal_percentage']:.1f} ± {cl_info['total_removal_percentage_std']:.1f}%
                    """
                else:
                    # Single-run results
                    cl_text = f"""
                    <b>Confident Learning Data Filtering:</b><br/>
                    • Original training set size: {cl_info.get('total_original_size', 'N/A')} cities<br/>
                    • Filtered training set size: {cl_info.get('total_filtered_size', 'N/A')} cities<br/>
                    • Outliers removed: {cl_info.get('total_removed_count', 0)} cities ({cl_info.get('total_removal_percentage', 0):.1f}%)<br/>
                    • Outlier detection method: {cl_info.get('latitude_filtering', {}).get('outlier_method', 'N/A').upper()}
                    """
                    
                    # Add removed cities if available (only for non-k-fold)
                    lat_filtering = cl_info.get('latitude_filtering', {})
                    lon_filtering = cl_info.get('longitude_filtering', {})
                    
                    if 'removed_cities' in lat_filtering and lat_filtering['removed_cities']:
                        removed_cities = lat_filtering['removed_cities']
                        if len(removed_cities) <= 10:
                            cities_text = ", ".join(removed_cities)
                        else:
                            cities_text = ", ".join(removed_cities[:10]) + f" ... and {len(removed_cities) - 10} more"
                        cl_text += f"<br/>• Cities removed (latitude filtering): {cities_text}"
                    
                    if 'removed_cities' in lon_filtering and lon_filtering['removed_cities']:
                        removed_cities = lon_filtering['removed_cities']
                        if len(removed_cities) <= 10:
                            cities_text = ", ".join(removed_cities)
                        else:
                            cities_text = ", ".join(removed_cities[:10]) + f" ... and {len(removed_cities) - 10} more"
                        cl_text += f"<br/>• Cities removed (longitude filtering): {cities_text}"
                
                story.append(Paragraph(cl_text, styles['Normal']))
                story.append(Spacer(1, 10))
            
            # Add regression plot
            if regression_plots and model_name in regression_plots:
                plot_path = regression_plots[model_name]
                if os.path.exists(plot_path):
                    img = Image(plot_path, width=5*inch, height=3.75*inch)
                    story.append(img)
                    story.append(Paragraph(f"<i>Regression analysis for {model_name} model</i>", styles['Normal']))
                    story.append(Spacer(1, 15))
            
            # Add map plot
            if map_plots and model_name in map_plots:
                map_path = map_plots[model_name]
                if os.path.exists(map_path):
                    img = Image(map_path, width=5*inch, height=3.75*inch)
                    story.append(img)
                    story.append(Paragraph(f"<i>Geographical distribution map for {model_name} model</i>", styles['Normal']))
                    story.append(Spacer(1, 15))
            
            # Add grid plot
            if grid_plots and model_name in grid_plots:
                grid_path = grid_plots[model_name]
                if os.path.exists(grid_path):
                    img = Image(grid_path, width=5*inch, height=3.75*inch)
                    story.append(img)
                    story.append(Paragraph(f"<i>Prediction grid visualization for {model_name} model</i>", styles['Normal']))
                    story.append(Spacer(1, 15))
            
            # Add error vector plot
            if error_vectors and model_name in error_vectors:
                vector_path = error_vectors[model_name]
                if os.path.exists(vector_path):
                    img = Image(vector_path, width=5*inch, height=3.75*inch)
                    story.append(img)
                    story.append(Paragraph(f"<i>Error vector field visualization for {model_name} model</i>", styles['Normal']))
                    story.append(Spacer(1, 15))
            
            # Add error heatmaps
            if error_heatmaps and model_name in error_heatmaps:
                heatmaps = error_heatmaps[model_name]
                
                if 'lat' in heatmaps and os.path.exists(heatmaps['lat']):
                    img = Image(heatmaps['lat'], width=5*inch, height=3.75*inch)
                    story.append(img)
                    story.append(Paragraph(f"<i>Latitude error distribution heatmap for {model_name} model</i>", styles['Normal']))
                    story.append(Spacer(1, 10))
                
                if 'lon' in heatmaps and os.path.exists(heatmaps['lon']):
                    img = Image(heatmaps['lon'], width=5*inch, height=3.75*inch)
                    story.append(img)
                    story.append(Paragraph(f"<i>Longitude error distribution heatmap for {model_name} model</i>", styles['Normal']))
                    story.append(Spacer(1, 20))
    
    # Add conclusions section
    story.append(Paragraph("Conclusions and Recommendations", heading_style))
    
    conclusions_text = _generate_conclusions(mae_r2_scores)
    story.append(Paragraph(conclusions_text, styles['Normal']))
    
    # Build the PDF with header/footer
    doc.build(story, onFirstPage=create_header_footer, onLaterPages=create_header_footer)
    
    return report_path


def _generate_enhanced_metrics_plot(output_dir, mae_r2_scores):
    """Generate an enhanced metrics comparison plot"""
    models = list(mae_r2_scores.keys())
    
    # Handle both uppercase and lowercase key formats
    mae_lat = [mae_r2_scores[model].get("MAE_Lat", mae_r2_scores[model].get("mae_lat", 0)) for model in models]
    mae_lon = [mae_r2_scores[model].get("MAE_Lon", mae_r2_scores[model].get("mae_lon", 0)) for model in models]
    r2_lat = [max(mae_r2_scores[model].get("R2_Lat", mae_r2_scores[model].get("r2_lat", 0)), 0.0) for model in models]
    r2_lon = [max(mae_r2_scores[model].get("R2_Lon", mae_r2_scores[model].get("r2_lon", 0)), 0.0) for model in models]

    # Create a figure with better styling and compact layout
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    fig.suptitle('Model Performance Comparison', fontsize=16, fontweight='bold', y=0.98)

    # Color palette
    colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']
    
    # Latitude R² subplot
    bars1 = axes[0, 0].bar(models, r2_lat, color=colors[:len(models)], alpha=0.8, edgecolor='black', linewidth=0.5)
    axes[0, 0].set_title("Latitude R² Scores", fontweight='bold')
    axes[0, 0].set_ylabel("R² Score")
    axes[0, 0].tick_params(axis="x", rotation=45)
    axes[0, 0].set_ylim(0, 1.0)
    axes[0, 0].grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars1, r2_lat):
        height = bar.get_height()
        axes[0, 0].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{value:.3f}', ha='center', va='bottom', fontweight='bold')

    # Latitude MAE subplot
    bars2 = axes[0, 1].bar(models, mae_lat, color=colors[:len(models)], alpha=0.8, edgecolor='black', linewidth=0.5)
    axes[0, 1].set_title("Latitude MAE", fontweight='bold')
    axes[0, 1].set_ylabel("MAE")
    axes[0, 1].tick_params(axis="x", rotation=45)
    axes[0, 1].grid(True, alpha=0.3)
    
    for bar, value in zip(bars2, mae_lat):
        height = bar.get_height()
        axes[0, 1].text(bar.get_x() + bar.get_width()/2., height + max(mae_lat)*0.01,
                       f'{value:.3f}', ha='center', va='bottom', fontweight='bold')

    # Longitude R² subplot
    bars3 = axes[1, 0].bar(models, r2_lon, color=colors[:len(models)], alpha=0.8, edgecolor='black', linewidth=0.5)
    axes[1, 0].set_title("Longitude R² Scores", fontweight='bold')
    axes[1, 0].set_ylabel("R² Score")
    axes[1, 0].tick_params(axis="x", rotation=45)
    axes[1, 0].set_ylim(0, 1.0)
    axes[1, 0].grid(True, alpha=0.3)
    
    for bar, value in zip(bars3, r2_lon):
        height = bar.get_height()
        axes[1, 0].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                       f'{value:.3f}', ha='center', va='bottom', fontweight='bold')

    # Longitude MAE subplot
    bars4 = axes[1, 1].bar(models, mae_lon, color=colors[:len(models)], alpha=0.8, edgecolor='black', linewidth=0.5)
    axes[1, 1].set_title("Longitude MAE", fontweight='bold')
    axes[1, 1].set_ylabel("MAE")
    axes[1, 1].tick_params(axis="x", rotation=45)
    axes[1, 1].grid(True, alpha=0.3)
    
    for bar, value in zip(bars4, mae_lon):
        height = bar.get_height()
        axes[1, 1].text(bar.get_x() + bar.get_width()/2., height + max(mae_lon)*0.01,
                       f'{value:.3f}', ha='center', va='bottom', fontweight='bold')

    # Adjust layout and save the figure
    plt.tight_layout(rect=[0, 0, 1, 0.95])  # Leave space for suptitle
    metrics_barplot_path = os.path.join(output_dir, "metrics_comparison.png")
    plt.savefig(metrics_barplot_path, dpi=300, bbox_inches="tight", facecolor='white')
    plt.close()
    
    return metrics_barplot_path


def _generate_conclusions(mae_r2_scores):
    """Generate intelligent conclusions based on model performance"""
    if not mae_r2_scores:
        return "No performance data available for analysis."
    
    # Helper function to get value with either key format
    def get_metric(scores, metric_name):
        """Get metric value handling both uppercase and lowercase keys"""
        uppercase_key = metric_name
        lowercase_key = metric_name.lower()
        return scores.get(uppercase_key, scores.get(lowercase_key, 0))
    
    # Find best performing models
    best_lat_r2 = max(mae_r2_scores.items(), key=lambda x: get_metric(x[1], 'R2_Lat'))
    best_lon_r2 = max(mae_r2_scores.items(), key=lambda x: get_metric(x[1], 'R2_Lon'))
    best_lat_mae = min(mae_r2_scores.items(), key=lambda x: get_metric(x[1], 'MAE_Lat'))
    best_lon_mae = min(mae_r2_scores.items(), key=lambda x: get_metric(x[1], 'MAE_Lon'))
    
    # Get values
    best_lat_r2_val = get_metric(best_lat_r2[1], 'R2_Lat')
    best_lon_r2_val = get_metric(best_lon_r2[1], 'R2_Lon')
    best_lat_mae_val = get_metric(best_lat_mae[1], 'MAE_Lat')
    best_lon_mae_val = get_metric(best_lon_mae[1], 'MAE_Lon')
    
    conclusions = f"""
    <b>Key Findings:</b><br/><br/>
    
    • <b>Best Latitude Performance:</b> {best_lat_r2[0]} achieved the highest R² score ({best_lat_r2_val:.3f}) 
    for latitude predictions, while {best_lat_mae[0]} achieved the lowest MAE ({best_lat_mae_val:.3f}).<br/><br/>
    
    • <b>Best Longitude Performance:</b> {best_lon_r2[0]} achieved the highest R² score ({best_lon_r2_val:.3f}) 
    for longitude predictions, while {best_lon_mae[0]} achieved the lowest MAE ({best_lon_mae_val:.3f}).<br/><br/>
    
    <b>Recommendations:</b><br/><br/>
    
    • For archaeological applications requiring high precision, consider ensemble methods combining 
    the best-performing models for latitude and longitude predictions.<br/><br/>
    
    • The error distribution patterns shown in the heatmaps can guide field archaeologists in prioritizing 
    survey areas with higher confidence predictions.<br/><br/>
    
    • Future improvements could include incorporating additional geographical and historical features 
    such as terrain data, known Roman road networks, and settlement patterns.<br/><br/>
    
    • Regular model validation with newly discovered Roman sites will help maintain and improve 
    prediction accuracy over time.
    """
    
    return conclusions
