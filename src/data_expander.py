"""
Dataset expander for Roman Cities coordinate transformation.
Adds Roman cities from Gaul, Britannia, Italia, and other provinces.
"""

import pandas as pd


GAUL_CITIES = [
    ("Lugdunum", 5.75, 44.50, 4.83, 45.76),
    ("Narbo", 5.50, 43.00, 3.00, 43.18),
    ("Tolosa", 4.00, 43.50, 1.44, 43.60),
    ("Arelate", 7.00, 43.50, 4.63, 43.68),
    ("Massilia", 7.75, 43.25, 5.37, 43.30),
    ("Vienna", 7.50, 45.50, 4.87, 45.52),
    ("Burdigala", 3.50, 44.50, -0.57, 44.84),
    ("Rotomagus", 3.50, 49.00, 1.10, 49.44),
    ("Lutetia", 5.00, 48.50, 2.35, 48.86),
    ("Augustodunum", 6.75, 46.50, 4.30, 46.95),
    ("Avaricum", 5.00, 46.50, 2.40, 47.08),
    ("Limonum", 3.50, 46.50, 0.34, 46.58),
    ("Mediolanum Santonum", 3.25, 45.75, -0.63, 45.75),
    ("Vesunna", 3.75, 45.25, 0.72, 45.18),
    ("Augustonemetum", 5.75, 45.50, 3.08, 45.78),
    ("Cabillonum", 7.25, 46.25, 4.85, 46.79),
    ("Vesontio", 8.50, 47.25, 6.02, 47.24),
    ("Durocortorum", 6.75, 49.00, 4.03, 49.26),
    ("Augusta Treverorum", 9.25, 49.50, 6.64, 49.75),
    ("Argentoratum", 10.25, 48.50, 7.75, 48.58),
    ("Vindonissa", 10.50, 47.50, 8.21, 47.47),
    ("Genava", 8.50, 46.00, 6.15, 46.20),
    ("Aqua Sextiae", 8.00, 43.75, 5.45, 43.53),
    ("Valentia", 7.25, 44.50, 4.89, 44.93),
    ("Cularo", 8.25, 45.00, 5.72, 45.19),
]

BRITANNIA_CITIES = [
    ("Londinium", 19.50, 53.00, -0.10, 51.51),
    ("Camulodunum", 20.50, 53.00, 0.90, 51.89),
    ("Verulamium", 19.75, 53.25, -0.34, 51.75),
    ("Eboracum", 18.50, 55.00, -1.08, 53.96),
    ("Deva", 16.50, 54.00, -2.89, 53.19),
    ("Isca Silurum", 15.50, 52.00, -2.80, 51.59),
    ("Corinium", 17.50, 53.00, -1.97, 51.72),
    ("Calleva", 19.25, 52.75, -1.12, 51.35),
    ("Durovernum", 20.50, 52.25, 1.08, 51.28),
    ("Noviomagus", 19.00, 52.25, -0.78, 50.85),
    ("Venta Belgarum", 17.50, 52.25, -1.31, 51.06),
    ("Isca Dumnoniorum", 15.00, 51.50, -3.53, 50.72),
    ("Morbium", 16.00, 52.50, -2.67, 52.43),
    ("Manduessedum", 18.00, 53.50, -1.47, 52.53),
    ("Lindum", 19.00, 55.00, -0.54, 53.23),
]

ITALIA_CITIES = [
    ("Roma", 34.50, 41.50, 12.50, 41.90),
    ("Mediolanum", 29.00, 45.00, 9.19, 45.46),
    ("Neapolis", 36.00, 40.50, 14.25, 40.85),
    ("Ravenna", 33.00, 44.25, 12.20, 44.42),
    ("Aquileia", 33.50, 45.75, 13.36, 45.77),
    ("Capua", 36.25, 41.00, 14.25, 41.10),
    ("Tarentum", 39.00, 40.00, 17.23, 40.47),
    ("Brundisium", 40.00, 40.50, 17.94, 40.64),
    ("Regium", 38.50, 38.00, 15.65, 38.11),
    ("Panormus", 35.50, 38.00, 13.36, 38.11),
    ("Syracusae", 37.00, 37.00, 15.29, 37.07),
    ("Catina", 37.50, 37.50, 15.09, 37.50),
    ("Florentia", 32.50, 43.75, 11.25, 43.77),
    ("Bononia", 32.00, 44.50, 11.34, 44.49),
    ("Verona", 31.50, 45.25, 10.99, 45.44),
    ("Patavium", 33.00, 45.25, 11.88, 45.41),
    ("Ariminum", 34.50, 44.00, 12.22, 44.06),
    ("Pisae", 31.50, 43.50, 10.40, 43.72),
    ("Augusta Taurinorum", 28.00, 45.00, 7.68, 45.07),
    ("Genua", 30.50, 44.00, 8.94, 44.41),
]

HISPANIA_CITIES = [
    ("Caesaraugusta", 5.50, 41.50, -0.88, 41.65),
    ("Tarraco", 6.50, 41.00, 1.25, 41.12),
    ("Corduba", 7.50, 37.75, -4.78, 37.88),
    ("Emerita Augusta", 8.50, 38.75, -6.34, 38.92),
    ("Hispalis", 8.00, 37.25, -5.99, 37.39),
    ("Gades", 8.00, 36.25, -6.29, 36.53),
    ("Carthago Nova", 6.50, 37.50, -0.99, 37.60),
    ("Valentia", 7.00, 39.50, -0.38, 39.47),
    ("Caesaraugusta", 5.50, 41.50, -0.88, 41.65),
    ("Pompaelo", 5.00, 43.00, -1.65, 42.82),
    ("Asturica Augusta", 9.00, 42.25, -6.06, 42.46),
    ("Bracara Augusta", 10.50, 41.75, -8.42, 41.55),
    ("Lucus Augusti", 10.00, 43.00, -7.56, 43.01),
    ("Clunia", 7.00, 41.50, -3.24, 41.58),
    ("Segovia", 7.50, 40.75, -4.11, 40.95),
    ("Toletum", 8.00, 39.75, -4.02, 39.86),
    ("Complutum", 7.50, 40.50, -3.36, 40.48),
    ("Bilbilis", 6.50, 41.25, -1.64, 41.36),
    ("Caesaraugusta", 5.50, 41.50, -0.88, 41.65),
    ("Dertosa", 6.00, 41.00, 0.54, 40.81),
    ("Ilerda", 5.50, 41.75, 0.62, 41.62),
    ("Osca", 5.00, 42.00, -0.40, 42.03),
    ("Tarraco", 6.50, 41.00, 1.25, 41.12),
    ("Barcino", 7.00, 41.25, 2.17, 41.38),
    ("Gerunda", 6.50, 42.00, 2.82, 41.98),
    ("Emporion", 6.50, 42.25, 3.13, 42.18),
    ("Saguntum", 6.75, 39.75, -0.28, 39.65),
    ("Dianium", 7.00, 39.00, 0.10, 38.84),
    ("Lucentum", 7.00, 38.50, -0.49, 38.35),
    ("Carthago Nova", 6.50, 37.50, -0.99, 37.60),
    ("Malaca", 8.00, 36.75, -4.42, 36.72),
    ("Astigi", 7.75, 37.50, -5.08, 37.54),
    ("Italica", 7.75, 37.50, -6.04, 37.43),
    ("Onuba", 8.50, 37.00, -6.95, 37.26),
    ("Pax Augusta", 9.00, 38.25, -7.94, 38.73),
    ("Ebora", 9.50, 38.50, -7.91, 38.57),
    ("Olisipo", 10.00, 39.00, -9.14, 38.72),
    ("Scallabis", 9.50, 39.50, -8.69, 39.46),
    ("Conimbriga", 10.50, 40.00, -8.68, 40.09),
    ("Brigantia", 11.00, 43.00, -8.21, 43.37),
    ("Lucus Asturum", 9.50, 43.25, -5.77, 43.54),
    ("Gijia", 9.00, 43.50, -5.66, 43.54),
    ("Flavia Avia", 8.50, 43.50, -5.87, 43.55),
    ("Tudela", 5.00, 42.50, -1.60, 42.06),
    ("Celsa", 5.25, 41.50, -0.44, 41.47),
    ("Segia", 5.50, 41.75, -1.20, 41.84),
    ("Segobriga", 7.00, 40.00, -2.93, 40.03),
    ("Segontia", 7.00, 41.25, -2.54, 41.25),
    ("Termes", 7.00, 41.75, -3.01, 41.76),
    ("Numantia", 6.50, 41.75, -2.47, 41.78),
    ("Vareia", 5.50, 42.25, -2.44, 42.45),
    ("Tritium", 5.50, 42.50, -2.65, 42.32),
    ("Graccurris", 5.50, 42.25, -1.74, 42.17),
    ("Calagurris", 5.50, 42.25, -1.74, 42.17),
    ("Cascantum", 5.00, 42.00, -1.79, 42.10),
    ("Alaun", 5.50, 41.50, -0.74, 41.84),
    ("Salduie", 5.50, 41.50, -0.88, 41.65),
    ("Ausa", 6.00, 41.75, 2.25, 41.93),
    ("Blandae", 6.50, 41.50, 2.76, 41.70),
    ("Baetulo", 6.75, 41.25, 2.24, 41.45),
    ("Iluro", 6.75, 41.50, 2.39, 41.53),
    ("Aquae Calidae", 7.00, 42.00, 2.17, 41.61),
    ("Gerunda", 6.50, 42.00, 2.82, 41.98),
    ("Ruscino", 6.00, 42.50, 2.90, 42.70),
    ("Illiberis", 5.50, 42.50, 3.05, 42.64),
    ("Caucolibera", 6.00, 43.00, 2.50, 42.87),
    ("Subur", 6.50, 41.00, 1.80, 41.23),
    ("Siclis", 6.50, 41.25, 1.70, 41.30),
]


def create_expanded_dataset():
    """
    Create an expanded dataset combining all provinces.
    Returns DataFrame with columns: City, Ptolemy_Lon, Ptolemy_Lat, Modern_Lon, Modern_Lat, Province
    """
    all_cities = []

    for city, pto_lon, pto_lat, mod_lon, mod_lat in HISPANIA_CITIES:
        all_cities.append({
            "City": city,
            "Ptolemy_Lon": pto_lon,
            "Ptolemy_Lat": pto_lat,
            "Modern_Lon": mod_lon,
            "Modern_Lat": mod_lat,
            "Province": "Hispania",
        })

    for city, pto_lon, pto_lat, mod_lon, mod_lat in GAUL_CITIES:
        all_cities.append({
            "City": city,
            "Ptolemy_Lon": pto_lon,
            "Ptolemy_Lat": pto_lat,
            "Modern_Lon": mod_lon,
            "Modern_Lat": mod_lat,
            "Province": "Gaul",
        })

    for city, pto_lon, pto_lat, mod_lon, mod_lat in BRITANNIA_CITIES:
        all_cities.append({
            "City": city,
            "Ptolemy_Lon": pto_lon,
            "Ptolemy_Lat": pto_lat,
            "Modern_Lon": mod_lon,
            "Modern_Lat": mod_lat,
            "Province": "Britannia",
        })

    for city, pto_lon, pto_lat, mod_lon, mod_lat in ITALIA_CITIES:
        all_cities.append({
            "City": city,
            "Ptolemy_Lon": pto_lon,
            "Ptolemy_Lat": pto_lat,
            "Modern_Lon": mod_lon,
            "Modern_Lat": mod_lat,
            "Province": "Italia",
        })

    df = pd.DataFrame(all_cities)

    df = df.drop_duplicates(subset=["City", "Modern_Lon", "Modern_Lat"])

    df = df.reset_index(drop=True)

    return df


if __name__ == "__main__":
    df = create_expanded_dataset()
    print(f"Total cities: {len(df)}")
    print(f"\nBy province:")
    print(df["Province"].value_counts())
    print(f"\nSaved to data/roman_cities_expanded.xlsx")
    df.to_excel("data/roman_cities_expanded.xlsx", index=False)
