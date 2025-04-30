import geopandas as gpd
import matplotlib.pyplot as plt
import pandas as pd
from shapely.geometry import Point, box


def plot_roman_cities(
    filename,
    output_path,
    modern_lat_col,
    modern_lon_col,
    ptolemy_lat_col,
    ptolemy_lon_col,
    city_col,
):
    # Load Excel file
    df = pd.read_excel(filename)

    # Automatically display the column names for reference
    print("Columns in file:", df.columns.tolist())

    # Create GeoDataFrames
    gdf_modern = gpd.GeoDataFrame(
        df, geometry=gpd.points_from_xy(df[modern_lon_col], df[modern_lat_col])
    )
    gdf_modern.set_crs(epsg=4326, inplace=True)

    gdf_ptolemy = gpd.GeoDataFrame(
        df, geometry=gpd.points_from_xy(df[ptolemy_lon_col], df[ptolemy_lat_col])
    )
    gdf_ptolemy.set_crs(epsg=4326, inplace=True)

    # Load a more detailed map of Spain and Portugal
    spain_portugal = gpd.read_file(
        "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_10m_admin_0_countries.geojson"
    )
    spain_portugal = spain_portugal[spain_portugal["ADMIN"].isin(["Spain", "Portugal"])]

    # Filter to include only the Iberian Peninsula (exclude Atlantic islands)
    # Define bounding box for Iberian Peninsula
    iberian_bounds = box(-10, 36, 4, 44)

    # Clip the GeoDataFrame to the Iberian Peninsula
    spain_portugal = spain_portugal.clip(iberian_bounds)

    # Plot
    fig, ax = plt.subplots(figsize=(12, 12))
    spain_portugal.plot(ax=ax, color="lightgray", edgecolor="black")
    gdf_modern.plot(ax=ax, color="blue", markersize=10, label="Modern Coordinates")
    gdf_ptolemy.plot(ax=ax, color="red", markersize=10, marker="x", label="Ptolemaic Coordinates")

    # Label each city (modern in blue, Ptolemaic in red)
    for x, y, name in zip(gdf_modern.geometry.x, gdf_modern.geometry.y, df[city_col]):
        ax.text(x + 0.05, y + 0.05, name, fontsize=8, color="blue")
    for x, y, name in zip(gdf_ptolemy.geometry.x, gdf_ptolemy.geometry.y, df[city_col]):
        ax.text(x + 0.05, y - 0.05, name, fontsize=8, color="red")

    plt.legend()
    plt.title("Roman Cities in Spain: Modern vs Ptolemaic Coordinates")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.grid(True)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":
    file_path = "data/roman_cities.xlsx"  # Replace with your file path
    plot_roman_cities(
        file_path,
        output_path="out/roman_cities_plot.png",
        modern_lat_col="Modern_Lat",
        modern_lon_col="Modern_Lon",
        ptolemy_lat_col="Ptolemy_Lat",
        ptolemy_lon_col="Ptolemy_Lon",
        city_col="City",
    )
