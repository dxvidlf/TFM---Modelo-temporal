from utils.convertir_periodo import convertir_periodo
from utils.normalizar_nombre import normalizar_nombre
from utils.resample_monthly_hybrid import resample_monthly_hybrid
import pandas as pd
import os

class TimeSeriesDataset:
    def __init__(self):
        self.base_path = os.path.join(os.getcwd(),'csv')
        self.global_end_date = "2025-06-01"
        self.provincias = []
        self.precio = self.__obtener_precio_vivienda()
        self.num_hipotecas = self.__obtener_hipotecas("Número de hipotecas")
        self.importe_hipotecas = self.__obtener_hipotecas("Importe de hipotecas")
        self.interes_inicial_fijo = self.__obtener_interes_inicial("Fijo")
        self.interes_inicial_variable = self.__obtener_interes_inicial("Variable")
        self.plazo_hipotecas = self.__obtener_plazo_hipotecas()
        self.hipotecas_canceladas = self.__obtener_hipotecas_canceladas()
        self.ipc = self.__obtener_ipc()
        self.salario_medio = self.__obtener_salario_medio()
        self.tasa_empleo = self.__obtener_tasa_empleo()
        self.pib = self.__obtener_pib()
        self.euribor = self.__obtener_euribor()
        self.turismo = self.__obtener_turismo()
        self.poblacion = self.__obtener_poblacion()

    def __process_provinces(self, df, column_name, process_func, series_type='float'):
        provinces_info = []
        for province in df[column_name].unique():
            subdf = df[df[column_name]==province].copy()
            subdf_processed = process_func(subdf) if process_func else subdf
            subdf_resampled = resample_monthly_hybrid(subdf_processed, self.global_start_date, self.global_end_date, series_type)
            subdf_resampled.columns = [province]
            provinces_info.append(subdf_resampled)
        return pd.concat(provinces_info, axis=1)

    def __obtener_precio_vivienda(self):
        df = pd.read_csv(os.path.join(self.base_path,"precio_vivienda.csv"), delimiter=",", parse_dates=["Fecha"], index_col="Fecha")
        df['Provincias'] = df['Provincias'].apply(normalizar_nombre)
        self.global_start_date = df.index.min()
        self.provincias = df["Provincias"].unique()
        return self.__process_provinces(df, 'Provincias', None, 'int')
    
    def __obtener_hipotecas(self, tipo: str):
        df = pd.read_csv(os.path.join(self.base_path,"num_importe_hipotecas.csv"), delimiter=";")
        df["Provincias"] = df["Provincias"].apply(normalizar_nombre)
        
        def process_func(subdf):
            out = subdf[subdf["Número e importe"] == tipo].copy()
            out.index = pd.to_datetime(out["Periodo"], format="%YM%m")
            out["Total"] = out["Total"].str.replace(".", "").astype(int)
            return out.drop(columns=["Periodo", "Número e importe", "Provincias", "Entidad que concede el préstamo"], errors="ignore")
        
        return self.__process_provinces(df, 'Provincias', process_func, 'int')

    def __obtener_interes_inicial(self, tipo: str):
        df = pd.read_csv(os.path.join(self.base_path,"interes_inicial.csv"), delimiter=";")
        df = df[df["Naturaleza de la finca"] == "Viviendas"].drop(columns=["Naturaleza de la finca"])
        df["Total"] = df["Total"].apply(lambda x: float(str(x).replace(",", ".")))
        out = df[df["Tipo de interes"] == tipo].copy()
        out.index = pd.to_datetime(out["Periodo"], format="%YM%m")
        out = out.drop(columns=["Periodo", "Tipo de interes"])
        subdf = resample_monthly_hybrid(out, self.global_start_date, self.global_end_date)
        subdf.columns = ["Nacional"]
        return subdf

    def __obtener_plazo_hipotecas(self):
        df = (pd.read_csv(os.path.join(self.base_path,"plazo_hipotecas.csv"), delimiter=";")
              .query("`Naturaleza de la finca` == 'Viviendas'")
              .assign(Periodo=lambda d: pd.to_datetime(d["Periodo"], format="%YM%m"))
              .set_index("Periodo")
              .drop(columns=["Naturaleza de la finca"]))
        plazo_hipotecas = resample_monthly_hybrid(df, self.global_start_date, self.global_end_date, "int")
        plazo_hipotecas.columns = ['Nacional']
        return plazo_hipotecas

    def __obtener_hipotecas_canceladas(self):
        df = pd.read_csv(os.path.join(self.base_path,"hipotecas_canceladas.csv"), delimiter=";")
        df["Provincias"] = df["Provincias"].apply(normalizar_nombre)
        
        def process_func(subdf):
            filtered = subdf[(subdf["Provincias"] == subdf["Provincias"].iloc[0]) & (subdf["Naturaleza de la finca"] == "Total fincas")].copy()
            filtered["Total"] = filtered["Total"].astype(str).str.replace(".", "", regex=False).astype(int)
            filtered["Periodo"] = pd.to_datetime(filtered["Periodo"], format="%YM%m")
            return filtered.groupby('Periodo').sum()[['Total']]
        
        return self.__process_provinces(df, 'Provincias', process_func, 'int')

    def __obtener_ipc(self):
        df = pd.read_csv(os.path.join(self.base_path,"ipc.csv"), delimiter=";")
        df["Provincias"] = df["Provincias"].apply(normalizar_nombre)
        df_filtered = df[(df["Subgrupos"] == "041 Alquiler de vivienda") & (df["Tipo de dato"] == "Índice")].copy()
        
        def process_func(subdf):
            subdf["Periodo"] = pd.to_datetime(subdf["Periodo"], format="%YM%m")
            subdf = subdf.set_index("Periodo")
            subdf["Total"] = pd.to_numeric(subdf["Total"].astype(str).str.replace(",", "."), errors="coerce")
            return subdf[["Total"]]
        
        return self.__process_provinces(df_filtered, 'Provincias', process_func)

    def __obtener_salario_medio(self):
        df = pd.read_csv(os.path.join(self.base_path,"salario_medio.csv"), delimiter=";")
        df["Comunidades y Ciudades Autonómas"] = df["Comunidades y Ciudades Autonómas"].apply(normalizar_nombre)
        df_filtered = df[(df["Decil"] == "Total decil") & (df["Tipo de jornada"] == "Total")].copy()
        
        def process_func(subdf):
            subdf["Total"] = pd.to_numeric(subdf["Total"].astype(str).str.replace(".", "").str.replace(",", "."), errors="coerce")
            subdf["Periodo"] = pd.to_datetime(subdf["Periodo"], format="%Y")
            subdf = subdf.set_index("Periodo")
            return subdf[["Total"]]
        
        return self.__process_provinces(df_filtered, 'Comunidades y Ciudades Autonómas', process_func)

    def __obtener_tasa_empleo(self):
        df = pd.read_csv(os.path.join(self.base_path,"tasa_paro.csv"), delimiter=";")
        df["Provincias"] = df["Provincias"].apply(normalizar_nombre)
        df_filtered = df[(df["Sexo"] == "Ambos sexos") & (df["Tasas"] == "Tasa de empleo de la población")].copy()
        
        def process_func(subdf):
            subdf["Total"] = pd.to_numeric(subdf["Total"].astype(str).str.replace(".", "").str.replace(",", "."), errors="coerce")
            subdf["Periodo_convertido"] = subdf["Periodo"].apply(convertir_periodo)
            subdf["Periodo"] = pd.to_datetime(subdf["Periodo_convertido"], format="%YM%m")
            subdf = subdf.set_index("Periodo")
            return subdf[["Total"]]
        
        return self.__process_provinces(df_filtered, 'Provincias', process_func)

    def __obtener_pib(self):
        df = pd.read_csv(os.path.join(self.base_path,"pib_per_capita.csv"))
        df["Territorio"] = df["Territorio"].apply(normalizar_nombre)
        
        def process_func(subdf):
            melted = subdf.melt(id_vars="Territorio", var_name="Año", value_name="PIB").sort_values("Año")
            melted["PIB"] = pd.to_numeric(melted["PIB"].astype(str).str.replace(".", "").str.replace(",", "."), errors="coerce")
            melted["Periodo"] = pd.to_datetime(melted["Año"], format="%Y")
            melted = melted.set_index("Periodo")
            return melted[["PIB"]]
        
        return self.__process_provinces(df, 'Territorio', process_func)

    def __obtener_euribor(self):
        df = (pd.read_csv(os.path.join(self.base_path,"euribor.csv"))
              .assign(Fecha=lambda d: pd.to_datetime(d["Fecha"], format="%Y-%m-%d"),
                     Valor=lambda d: d["Valor"].astype(str).str.rstrip("%").astype(float))
              .set_index("Fecha"))
        euribor = resample_monthly_hybrid(df, self.global_start_date, self.global_end_date)
        euribor.columns = ["Nacional"]
        return euribor

    def __obtener_turismo(self):
        def procesar_territorio(subdf, start_date, end_date):
            subdf["Total"] = pd.to_numeric(subdf["Total"].astype(str).str.replace(".", ""), errors="coerce")
            subdf["Periodo"] = pd.to_datetime(subdf["Periodo"], format="%YM%m")
            subdf = subdf.set_index("Periodo")
            return resample_monthly_hybrid(subdf[["Total"]], start_date, end_date, 'int')

        df = pd.read_csv(os.path.join(self.base_path,"turismo.csv"), delimiter=";", low_memory=False)
        df_filtered = df[(df["Viajeros y pernoctaciones"] == "Viajero") & (df["Residencia: Nivel 2"] == "Residentes en el Extranjero")].copy()

        territories_info, territory_names = [], []
        all_territories = []

        df_provinces = df_filtered[(~df_filtered["Provincias"].isna()) & (df_filtered["Comunidades y Ciudades Autónomas"].notna())].copy()
        if not df_provinces.empty:
            df_provinces["Provincias"] = df_provinces["Provincias"].apply(normalizar_nombre)
            all_territories.extend([("provincia", p) for p in df_provinces["Provincias"].unique() if p != "Nacional"])

        df_ciudades = df_filtered[(df_filtered["Provincias"].isna()) & (df_filtered["Comunidades y Ciudades Autónomas"].notna())].copy()
        if not df_ciudades.empty:
            df_ciudades["Comunidades y Ciudades Autónomas"] = df_ciudades["Comunidades y Ciudades Autónomas"].apply(normalizar_nombre)
            all_territories.extend([("ciudad", c) for c in ["Ceuta", "Melilla"] if c in df_ciudades["Comunidades y Ciudades Autónomas"].unique()])

        for tipo, territorio in sorted(all_territories, key=lambda x: x[1]):
            subdf = (df_provinces[df_provinces["Provincias"] == territorio] if tipo == "provincia" 
                    else df_ciudades[df_ciudades["Comunidades y Ciudades Autónomas"] == territorio]).copy()
            subdf_resampled = procesar_territorio(subdf, self.global_start_date, self.global_end_date)
            territories_info.append(subdf_resampled)
            territory_names.append(territorio)

        df_nacional = df_filtered[(df_filtered["Comunidades y Ciudades Autónomas"].isna()) & (df_filtered["Provincias"].isna())].copy()
        if not df_nacional.empty:
            nacional_resampled = procesar_territorio(df_nacional, self.global_start_date, self.global_end_date)
            territories_info.append(nacional_resampled)
            territory_names.append("Nacional")

        turismo = pd.concat(territories_info, axis=1)
        turismo.columns = territory_names
        return turismo

    def __obtener_poblacion(self):
        def process_poblacion_df(df_path, delimiter=";", format_year="%Y"):
            df = pd.read_csv(os.path.join(self.base_path, df_path), delimiter=delimiter, low_memory=False)
            if 'Edad (año a año)' in df.columns:
                df = df[(df["Edad (año a año)"] == "TOTAL EDADES") & (df["Sexo"] == "Ambos sexos") & (df['Españoles/Extranjeros']=='TOTAL')]
            elif 'Sexo' in df.columns:
                df.loc[(df['Comunidades y Ciudades Autónomas'].isna() & df['Provincias'].isna()), 'Provincias'] = 'Nacional'
                df = df[df['Sexo'] == 'Total'].dropna(subset='Provincias')
            
            df["Provincias"] = df["Provincias"].apply(normalizar_nombre)
            provinces_info = []
            
            for province in df["Provincias"].unique():
                subdf = df[df["Provincias"] == province].copy()
                subdf["Total"] = pd.to_numeric(subdf["Total"].astype(str).str.replace(".", ""), errors="coerce")
                subdf["Periodo"] = pd.to_datetime(subdf["Periodo"], format=format_year, errors="coerce")
                subdf = subdf.set_index("Periodo")[["Total"]]
                
                if df_path == "poblacion_1998_2022.csv":
                    subdf_resampled = resample_monthly_hybrid(subdf, self.global_start_date, subdf.index.max().strftime("%Y-%m-%d"))
                else:
                    subdf_resampled = resample_monthly_hybrid(subdf, subdf.index.min().strftime("%Y-%m-%d"), self.global_end_date)
                
                subdf_resampled.columns = [province]
                provinces_info.append(subdf_resampled)
            
            return pd.concat(provinces_info, axis=1)

        poblacion_1 = process_poblacion_df("poblacion_1998_2022.csv")
        poblacion_2 = process_poblacion_df("poblacion_2021_2024.csv")

        common_cols = sorted(set(poblacion_1.columns) & set(poblacion_2.columns))
        p1, p2 = poblacion_1[common_cols].copy(), poblacion_2[common_cols].copy()
        p1, p2 = p1.align(p2, join="outer", axis=0)
        poblacion = (p1.add(p2, fill_value=0)) / ((~p1.isna()).astype(int) + (~p2.isna()).astype(int))

        cols = [c for c in poblacion.columns if c != "Nacional"]
        if "Nacional" in poblacion.columns:
            cols.append("Nacional")
        return poblacion[cols].round().astype(int)
    
    def obtener_dataset(self, provincia: str = None):
        if provincia is None:
            provincia = 'Nacional'
        
        df = pd.DataFrame()
        for atributo in [name for name, value in vars(self).items() if isinstance(value, pd.DataFrame)]:
            dataframe_attr = getattr(self, atributo)
            col_a_usar = provincia if provincia in dataframe_attr.columns else 'Nacional' # Usar la provincia si existe, sino usar 'Nacional'
            df[atributo] = dataframe_attr[[col_a_usar]].copy()
        
        return df

# if __name__ == '__main__':
#     tsd = TimeSeriesDataset()
#     data = tsd.obtener_dataset()
#     print(data)