import os

import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.platypus import Image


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
    grid_plots=None,  # New parameter for grid plots
    error_heatmaps=None,  # New parameter for error heatmaps
    mae_r2_scores=None,
):
    """
    Generates a PDF report summarizing the results of the models.

    Args:
        output_dir (str): Directory where the report will be saved.
        report_filename (str): Name of the PDF report file. Default is "model_results_report.pdf".
        regression_plots (dict): Dictionary containing paths to regression plots for each model.
        map_plots (dict): Dictionary containing paths to map plots for each model.
        grid_plots (dict): Dictionary containing paths to grid plots for each model.  # New description
        error_heatmaps (dict): Dictionary containing paths to error heatmap plots for each model. Each entry should have 'lat' and 'lon' keys.
        mae_r2_scores (dict): Dictionary containing MAE and R² scores for each model.

    Returns:
        str: Path to the generated PDF report.
    """
    # Ensure the output directory exists
    os.makedirs(output_dir, exist_ok=True)

    # Path to save the PDF report
    report_path = os.path.join(output_dir, report_filename)

    # Create a canvas for the PDF
    c = canvas.Canvas(report_path, pagesize=letter)
    width, height = letter

    # Title
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, height - 50, "Model Results Report")

    # Adding summary:

    overview_text = (
        "Roman cities and roads, once correctly identified, can be appropriately conserved, "
        "ensuring the preservation of invaluable historical and cultural heritage. The correct "
        "identification of Roman transport routes will also vindicate the accuracy of recent studies "
        "on the network of Roman transport infrastructure, shedding light on its connectivity, "
        "functionality, and impact on ancient societies.\n\n"
        "With this aim in mind, this project presents a set of methods to estimate the modern locations "
        "of ancient Roman cities. These methods rely on regression models that map ancient Ptolemaic "
        "coordinates of cities to their modern counterparts, using already known Roman cities as reference points. "
        "This approach not only aids in the conservation of Roman cities and roads but also provides researchers "
        "with a powerful tool to estimate the locations of unknown cities, further enriching our understanding of Roman history."
    )

    wrapped_text = wrap_text(overview_text, max_width=500, font_size=12)

    c.setFont("Helvetica", 12)
    text_object = c.beginText(50, height - 100)
    text_object.setFont("Helvetica", 12)
    y_position = height - 100
    line_height = 14
    for line in wrapped_text:
        c.drawString(50, y_position, line)
        y_position -= line_height
    c.drawText(text_object)

    # Add a page break
    c.showPage()

    # Add a summary for each model
    y_position = height - 100
    for model_name in regression_plots.keys():
        # Add model name
        c.setFont("Helvetica-Bold", 14)
        c.drawString(50, y_position, f"Model: {model_name}")
        y_position -= 20

        # Add MAE and R² scores
        if mae_r2_scores and model_name in mae_r2_scores:
            scores = mae_r2_scores[model_name]
            c.setFont("Helvetica", 12)
            c.drawString(
                70,
                y_position,
                f"Latitude - MAE: {scores['MAE_Lat']:.2f}, R²: {scores['R2_Lat']:.2f}",
            )
            y_position -= 15
            c.drawString(
                70,
                y_position,
                f"Longitude - MAE: {scores['MAE_Lon']:.2f}, R²: {scores['R2_Lon']:.2f}",
            )
            y_position -= 20

        # Add regression plot
        if regression_plots and model_name in regression_plots:
            plot_path = regression_plots[model_name]
            if os.path.exists(plot_path):
                try:
                    img = Image(plot_path, width=400, height=300)
                    img.drawOn(c, 50, y_position - 300)
                    y_position -= 320
                except Exception as e:
                    c.setFont("Helvetica", 10)
                    c.drawString(70, y_position, f"Error loading regression plot: {e}")
                    y_position -= 20

        # Add a page break before map plots
        c.showPage()
        y_position = height - 100

        # Add map plot
        if map_plots and model_name in map_plots:
            map_path = map_plots[model_name]
            if os.path.exists(map_path):
                try:
                    img = Image(map_path, width=400, height=300)
                    img.drawOn(c, 50, y_position - 300)
                    y_position -= 320
                except Exception as e:
                    c.setFont("Helvetica", 10)
                    c.drawString(70, y_position, f"Error loading map plot: {e}")
                    y_position -= 20

        # Add grid plot
        if grid_plots and model_name in grid_plots:  # New section for grid plots
            grid_path = grid_plots[model_name]
            if os.path.exists(grid_path):
                try:
                    img = Image(grid_path, width=400, height=300)
                    img.drawOn(c, 50, y_position - 300)
                    y_position -= 320
                except Exception as e:
                    c.setFont("Helvetica", 10)
                    c.drawString(70, y_position, f"Error loading grid plot: {e}")
                    y_position -= 20

        # Add error heatmaps
        if error_heatmaps and model_name in error_heatmaps:
            heatmaps = error_heatmaps[model_name]
            
            # Add latitude error heatmap
            if 'lat' in heatmaps and os.path.exists(heatmaps['lat']):
                # Add page break if needed
                if y_position < 350:
                    c.showPage()
                    y_position = height - 50
                
                try:
                    c.setFont("Helvetica-Bold", 12)
                    c.drawString(50, y_position, "Latitude Error Heatmap")
                    y_position -= 20
                    
                    img = Image(heatmaps['lat'], width=400, height=300)
                    img.drawOn(c, 50, y_position - 300)
                    y_position -= 320
                except Exception as e:
                    c.setFont("Helvetica", 10)
                    c.drawString(70, y_position, f"Error loading latitude heatmap: {e}")
                    y_position -= 20
            
            # Add longitude error heatmap
            if 'lon' in heatmaps and os.path.exists(heatmaps['lon']):
                # Add page break if needed
                if y_position < 350:
                    c.showPage()
                    y_position = height - 50
                
                try:
                    c.setFont("Helvetica-Bold", 12)
                    c.drawString(50, y_position, "Longitude Error Heatmap")
                    y_position -= 20
                    
                    img = Image(heatmaps['lon'], width=400, height=300)
                    img.drawOn(c, 50, y_position - 300)
                    y_position -= 320
                except Exception as e:
                    c.setFont("Helvetica", 10)
                    c.drawString(70, y_position, f"Error loading longitude heatmap: {e}")
                    y_position -= 20

        # Add a page break if space is insufficient
        if y_position < 100:
            c.showPage()
            y_position = height - 50

    # Generate separate barplots for latitude and longitude metrics in subplots
    if mae_r2_scores:
        models = list(mae_r2_scores.keys())
        mae_lat = [mae_r2_scores[model]["MAE_Lat"] for model in models]
        mae_lon = [mae_r2_scores[model]["MAE_Lon"] for model in models]
        r2_lat = [mae_r2_scores[model]["R2_Lat"] for model in models]
        r2_lon = [mae_r2_scores[model]["R2_Lon"] for model in models]

        # Create a figure with 2x2 subplots
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Latitude R² subplot
        axes[0, 0].bar(models, r2_lat, color="green", alpha=0.7)
        axes[0, 0].set_title("Latitude R²")
        axes[0, 0].set_ylabel("R² Scores")
        axes[0, 0].tick_params(axis="x", rotation=45)
        axes[0, 0].set_ylim(min(r2_lat) - 0.05, 1.0)  # Adjust y-axis range

        # Latitude MAE subplot
        axes[0, 1].bar(models, mae_lat, color="blue", alpha=0.7)
        axes[0, 1].set_title("Latitude MAE")
        axes[0, 1].set_ylabel("MAE Scores")
        axes[0, 1].tick_params(axis="x", rotation=45)

        # Longitude R² subplot
        axes[1, 0].bar(models, r2_lon, color="green", alpha=0.7)
        axes[1, 0].set_title("Longitude R²")
        axes[1, 0].set_ylabel("R² Scores")
        axes[1, 0].tick_params(axis="x", rotation=45)
        axes[1, 0].set_ylim(min(r2_lon) - 0.05, 1.0)  # Adjust y-axis range

        # Longitude MAE subplot
        axes[1, 1].bar(models, mae_lon, color="blue", alpha=0.7)
        axes[1, 1].set_title("Longitude MAE")
        axes[1, 1].set_ylabel("MAE Scores")
        axes[1, 1].tick_params(axis="x", rotation=45)

        # Adjust layout and save the figure
        plt.tight_layout()
        metrics_barplot_path = os.path.join(output_dir, "metrics_comparison.png")
        plt.savefig(metrics_barplot_path, dpi=300, bbox_inches="tight")
        plt.close()

        # Add the combined barplot to the PDF
        if os.path.exists(metrics_barplot_path):
            c.showPage()
            c.drawImage(metrics_barplot_path, 50, height - 400, width=500, height=300)

    # Save the PDF
    c.save()

    return report_path
