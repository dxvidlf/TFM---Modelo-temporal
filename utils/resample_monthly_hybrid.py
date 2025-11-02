import pandas as pd
import numpy as np
from scipy import interpolate
import matplotlib.pyplot as plt
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from sklearn.linear_model import LinearRegression

def resample_monthly_hybrid(
    df,
    start_date,
    end_date,
    series_type: str = "float",
    show_plot: bool = False,
    extrapolation_method: str = "linear",
    lookback: int = 12
):
    """
    Resamplea una serie temporal a frecuencia mensual.
    """
    
    # 1. PREPARACIÓN DE DATOS
    start_date = pd.to_datetime(start_date)
    end_date = pd.to_datetime(end_date)
    
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    
    if len(df) == 0:
        raise ValueError("DataFrame vacío")
    
    # Trabajar solo con la primera columna
    column_name = df.columns[0]
    series = df[column_name].copy()
    
    # Convertir strings a float si es necesario
    if series.dtype == 'object':
        series = pd.to_numeric(series, errors='coerce')
    
    # Eliminar NaN y duplicados de fechas
    series = series.dropna()
    series = series.groupby(series.index).first()  # Eliminar duplicados manteniendo el primer valor
    
    if len(series) == 0:
        raise ValueError("No hay datos válidos después de la conversión")
    
    # 2. CREAR ÍNDICE MENSUAL COMPLETO
    monthly_index = pd.date_range(start=start_date, end=end_date, freq="MS")
    
    # 3. CREAR SERIE RESULTADO E IDENTIFICAR DATOS EXISTENTES Y FALTANTES
    result_values = []
    
    for date in monthly_index:
        if date in series.index:
            # Coincidencia exacta, usar valor original
            result_values.append(series.loc[date])
        else:
            # Marcar como faltante
            result_values.append(np.nan)
    
    result_series = pd.Series(result_values, index=monthly_index)
    
    # 4. IDENTIFICAR REGIONES PARA INTERPOLACIÓN/EXTRAPOLACIÓN
    original_start = series.index.min()
    original_end = series.index.max()
    
    # Máscaras para diferentes regiones
    before_data = result_series.index < original_start  # Extrapolación hacia atrás
    within_data = (result_series.index >= original_start) & (result_series.index <= original_end)  # Interpolación
    after_data = result_series.index > original_end  # Extrapolación hacia adelante
    
    # 5. INTERPOLACIÓN EN LA REGIÓN INTERNA
    if within_data.any():
        internal_series = result_series[within_data]
        if internal_series.isna().any():
            # Interpolar linealmente dentro del rango de datos
            internal_series = internal_series.interpolate(method='linear')
            result_series[within_data] = internal_series
    
    # 6. EXTRAPOLACIÓN HACIA ATRÁS
    if before_data.any():
        n_before = before_data.sum()
        
        if extrapolation_method == "linear":
            # Regresión lineal con los primeros puntos
            n_points = min(lookback, len(series))
            first_dates = series.index[:n_points]
            first_values = series.iloc[:n_points].values
            
            # Convertir fechas a timestamps
            X = np.array([d.timestamp() for d in first_dates]).reshape(-1, 1)
            y = first_values
            
            model = LinearRegression().fit(X, y)
            
            # Predecir para fechas anteriores
            before_dates = result_series.index[before_data]
            X_pred = np.array([d.timestamp() for d in before_dates]).reshape(-1, 1)
            predictions = model.predict(X_pred)
            
            result_series[before_data] = predictions
            
        elif extrapolation_method == "spline":
            try:
                # Usar suficientes puntos para spline
                n_points = min(len(series), 10)
                spline_dates = series.index[:n_points]
                spline_values = series.iloc[:n_points].values
                
                X_spline = np.array([d.timestamp() for d in spline_dates])
                spline = interpolate.UnivariateSpline(X_spline, spline_values, k=min(3, len(X_spline)-1), s=0)
                
                before_dates = result_series.index[before_data]
                X_pred = np.array([d.timestamp() for d in before_dates])
                predictions = spline(X_pred)
                
                result_series[before_data] = predictions
                
            except Exception:
                # Fallback: usar el primer valor
                result_series[before_data] = series.iloc[0]
                
        elif extrapolation_method == "holtwinters":
            # Para extrapolación hacia atrás, usar primer valor
            result_series[before_data] = series.iloc[0]
        
        else:
            # Método por defecto: primer valor
            result_series[before_data] = series.iloc[0]
    
    # 7. EXTRAPOLACIÓN HACIA ADELANTE
    if after_data.any():
        n_after = after_data.sum()
        
        if extrapolation_method == "linear":
            # Regresión lineal con los últimos puntos
            n_points = min(lookback, len(series))
            last_dates = series.index[-n_points:]
            last_values = series.iloc[-n_points:].values
            
            X = np.array([d.timestamp() for d in last_dates]).reshape(-1, 1)
            y = last_values
            
            model = LinearRegression().fit(X, y)
            
            after_dates = result_series.index[after_data]
            X_pred = np.array([d.timestamp() for d in after_dates]).reshape(-1, 1)
            predictions = model.predict(X_pred)
            
            result_series[after_data] = predictions
            
        elif extrapolation_method == "spline":
            try:
                n_points = min(len(series), 10)
                spline_dates = series.index[-n_points:]
                spline_values = series.iloc[-n_points:].values
                
                X_spline = np.array([d.timestamp() for d in spline_dates])
                spline = interpolate.UnivariateSpline(X_spline, spline_values, k=min(3, len(X_spline)-1), s=0)
                
                after_dates = result_series.index[after_data]
                X_pred = np.array([d.timestamp() for d in after_dates])
                predictions = spline(X_pred)
                
                result_series[after_data] = predictions
                
            except Exception:
                # Fallback: usar el último valor
                result_series[after_data] = series.iloc[-1]
                
        elif extrapolation_method == "holtwinters":
            try:
                if len(series) >= 3:
                    model = ExponentialSmoothing(
                        series.values, 
                        trend="add", 
                        seasonal=None
                    ).fit()
                    
                    forecast = model.forecast(n_after)
                    result_series[after_data] = forecast
                else:
                    result_series[after_data] = series.iloc[-1]
                    
            except Exception:
                result_series[after_data] = series.iloc[-1]
        
        else:
            # Método por defecto: último valor
            result_series[after_data] = series.iloc[-1]
    
    # 8. VERIFICACIÓN FINAL
    if result_series.isna().any():
        raise ValueError(f"Quedan {result_series.isna().sum()} valores NaN después de la interpolación/extrapolación")
    
    # 9. CONVERSIÓN DE TIPOS
    if series_type == "int":
        result_series = result_series.round().astype(int)
    else:
        result_series = result_series.astype(float)
    
    # 10. CREAR DATAFRAME RESULTADO
    result_df = pd.DataFrame({column_name: result_series})
    
    # 11. MOSTRAR GRÁFICO SI SE SOLICITA
    if show_plot:
        plt.figure(figsize=(12, 6))
        
        plt.scatter(series.index, series.values, 
                   color='blue', alpha=0.7, s=50, 
                   label=f'Datos originales ({len(series)} puntos)', zorder=3)
        
        plt.plot(result_df.index, result_df[column_name], 
                color='red', alpha=0.8, linewidth=2,
                label=f'Remuestreado ({len(result_df)} puntos)')
        
        # Marcar zonas de extrapolación
        if before_data.any():
            plt.axvspan(result_df.index[0], original_start, 
                       alpha=0.2, color='orange', 
                       label='Extrapolación hacia atrás')
        
        if after_data.any():
            plt.axvspan(original_end, result_df.index[-1], 
                       alpha=0.2, color='green',
                       label='Extrapolación hacia adelante')
        
        plt.title(f'Remuestreo mensual - Método: {extrapolation_method}')
        plt.xlabel('Fecha')
        plt.ylabel('Valor')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()
        
        print(f"Datos originales: {len(series)} puntos")
        print(f"Resultado: {len(result_df)} puntos")
        print(f"Extrapolación hacia atrás: {before_data.sum()} puntos")
        print(f"Interpolación: {within_data.sum()} puntos")
        print(f"Extrapolación hacia adelante: {after_data.sum()} puntos")
    
    return result_df
