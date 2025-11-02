import pandas as pd

def normalizar_nombre(nombre):
    """Función para normalizar nombres de provincias"""
    if pd.isna(nombre): 
        return None
    if nombre in ["Total Nacional", "Nacional"]:
        return "Nacional"
    try:
        float(nombre[0:2])  # Comprobamos si hay codigo
        nombre = nombre[2:].split("/")[0].strip()  # Quitar código
    except ValueError:
        nombre = nombre.split("/")[0].strip()

    if "," in nombre:
        parts = nombre.split(",")
        return f"{parts[1].strip()} {parts[0].strip()}"
    return nombre