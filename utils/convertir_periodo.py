def convertir_periodo(periodo_str):
    # Convertir periodo trimestral a mensual (T1->M01, T2->M04, T3->M07, T4->M10)
    try:
        year, trimestre = periodo_str.split("T")
        meses = ["01", "04", "07", "10"]  # Enero, Abril, Julio, Octubre
        mes = meses[int(trimestre) - 1]
        return f"{year}M{mes}"
    except:
        return None