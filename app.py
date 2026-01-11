import pandas as pd
import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
import warnings

# Matikan peringatan merah yang mengganggu
warnings.filterwarnings("ignore", category=DeprecationWarning)

# --- 1. SETUP & LOAD DATA ---
# [ESTETIKA 1] Mengganti tema ke PULSE (Nuansa Biru/Ungu Profesional)
app = dash.Dash(__name__, 
                external_stylesheets=[dbc.themes.LUX], 
                suppress_callback_exceptions=True)

server = app.server

# Load Data Utama
try:
    df = pd.read_csv('final_supply_chain_data.csv')
    df['Order Date'] = pd.to_datetime(df['Order Date'])
except FileNotFoundError:
    print("ERROR: File 'final_supply_chain_data.csv' tidak ditemukan.")
    df = pd.DataFrame()

# Load Data Forecast
try:
    df_forecast = pd.read_csv('forecast_results.csv')
    df_forecast['Date'] = pd.to_datetime(df_forecast['Date'])
    DATA_FORECAST_READY = True
except FileNotFoundError:
    DATA_FORECAST_READY = False

# Training Model Regresi
if not df.empty:
    X = df[['Shipping times', 'Order quantities']]
    y = df['Shipping costs']
    model = LinearRegression()
    model.fit(X, y)

# --- 2. PERSIAPAN DATA ---
if not df.empty:
    hub_lat, hub_lon = 21.1458, 79.0882
    df_grouped = df.groupby(['Location', 'Lat', 'Lon']).agg({
        'Revenue generated': 'sum', 'Defect rates': 'mean', 'Lead times': 'mean'
    }).reset_index()
    
    kota_list = df_grouped['Location'].unique()
    # Warna titik peta tetap variatif agar kontras
    warna_list = ['#FF5733', '#33FF57', '#3357FF', '#FF33A1', '#FFC300', '#DAF7A6', '#581845']
    color_map = {kota: warna_list[i % len(warna_list)] for i, kota in enumerate(kota_list)}
    df_grouped['Color'] = df_grouped['Location'].map(color_map)
    
    max_rev = df_grouped['Revenue generated'].max()
    df_grouped['Size'] = (df_grouped['Revenue generated'] / max_rev) * 30 + 15

# --- 3. LAYOUT VISUALISASI (PERBAIKAN WARNA GRAFIK) ---
if not df.empty:
    # TAB 1
    total_revenue = df['Revenue generated'].sum()
    avg_shipping_cost = df['Shipping costs'].mean()
    avg_defect_rate = df['Defect rates'].mean()

    top_suppliers = df.groupby('Supplier name')['Revenue generated'].sum().sort_values(ascending=False).head(5).reset_index()
    
    # [ESTETIKA] Bar Chart warna Biru Elegan (Bluyl)
    fig_supplier = px.bar(top_suppliers, x='Revenue generated', y='Supplier name', orientation='h',
                          title='Top 5 Supplier', template='plotly_white', 
                          color='Revenue generated', color_continuous_scale='Bluyl') # Ganti skala warna
    fig_supplier.update_layout(yaxis={'categoryorder':'total ascending'})

    # [ESTETIKA] Pie Chart warna Pastel
    transport_counts = df['Transportation modes'].value_counts().reset_index()
    fig_transport = px.pie(transport_counts, values='count', names='Transportation modes', 
                           title='Moda Transportasi', template='plotly_white', hole=0.5,
                           color_discrete_sequence=px.colors.qualitative.Pastel1)

    # TAB 2 (PETA)
    fig_map = go.Figure()
    for i, row in df_grouped.iterrows():
        fig_map.add_trace(go.Scattermapbox(
            mode="lines", lon=[row['Lon'], hub_lon], lat=[row['Lat'], hub_lat],
            line=dict(width=1.5, color='gray'), hoverinfo='none', showlegend=False
        ))
    fig_map.add_trace(go.Scattermapbox(
        mode="markers", lon=[hub_lon], lat=[hub_lat],
        marker=dict(size=15, color='black', opacity=1), name='Central Hub', hovertext='<b>Central Hub</b><br>(Gudang Pusat)'
    ))
    for i, row in df_grouped.iterrows():
        fig_map.add_trace(go.Scattermapbox(
            mode="markers", lon=[row['Lon']], lat=[row['Lat']],
            marker=dict(size=row['Size'], color=row['Color'], opacity=0.9),
            name=row['Location'],
            customdata=[[row['Location'], row['Revenue generated'], row['Defect rates'], row['Lead times']]],
            hovertemplate="<b>%{customdata[0]}</b><br>Rev: $%{customdata[1]:,.0f}<br>Defect: %{customdata[2]:.2f}%<extra></extra>"
        ))
    # [ESTETIKA] Peta Margin & Dragmode
    fig_map.update_layout(mapbox_style="open-street-map", mapbox_zoom=3.8, 
                          mapbox_center={"lat": 20.5937, "lon": 78.9629}, 
                          margin={"r":0,"t":40,"l":0,"b":0})

    # TAB 3
    # [ESTETIKA] Scatter Plot warna Elegan (Prism)
    fig_cluster = px.scatter(df, x='Price', y='Defect rates', color='Segment_Label', 
                             size='Revenue generated', title="Segmentasi Produk", template='plotly_white',
                             color_discrete_sequence=px.colors.qualitative.Prism)

    # TAB 4
    if DATA_FORECAST_READY:
        fig_forecast = go.Figure()
        fig_forecast.add_trace(go.Scatter(x=df['Order Date'], y=df['Number of products sold'], mode='lines', name='Data Historis', line=dict(color='#1f77b4')))
        fig_forecast.add_trace(go.Scatter(x=df_forecast['Date'], y=df_forecast['Forecasted_Sales'], mode='lines', name='Prediksi', line=dict(color='#ff7f0e', dash='dash', width=2)))
        fig_forecast.add_trace(go.Scatter(x=df_forecast['Date'], y=df_forecast['Upper_Bound'], mode='lines', line=dict(width=0), showlegend=False, hoverinfo='skip'))
        fig_forecast.add_trace(go.Scatter(x=df_forecast['Date'], y=df_forecast['Lower_Bound'], mode='lines', line=dict(width=0), fill='tonexty', fillcolor='rgba(255, 127, 14, 0.2)', name='Interval 95%'))
        fig_forecast.update_layout(title='Peramalan Penjualan (ARIMA)', template='plotly_white', xaxis_title='Tanggal', yaxis_title='Sales', hovermode="x unified")
    else:
        fig_forecast = {}

# --- 4. KOMPONEN LAYOUT BARU (Navbar & Cards) ---

# [ESTETIKA 2] Navbar Biru Profesional
navbar = dbc.NavbarSimple(
    brand="Supply Chain Dashboard",
    brand_href="#",
    color="primary", # Mengambil warna biru/ungu dari tema
    dark=True,
    className="mb-4 shadow"
)

# Helper untuk membuat KPI Card dengan Icon (Simulasi Icon dengan Text/Class)
def create_kpi_card(title, value, color_class):
    return dbc.Card(
        dbc.CardBody([
            html.H6(title, className="text-uppercase text-muted mb-2", style={'fontSize': '12px', 'letterSpacing': '1px'}),
            html.H3(value, className=f"text-{color_class} font-weight-bold")
        ]), 
        className="mb-4 shadow-sm border-0" # Efek bayangan & tanpa garis tepi
    )

# --- 5. MAIN LAYOUT UTAMA ---
app.layout = html.Div([ # Wrapper utama Background Abu-abu
    navbar,
    
    dbc.Container([
        # Navigasi Tab dengan style yang lebih tegas
        dbc.Row([
            dbc.Col(
                dcc.Tabs(id="main-tabs", value='tab-1', children=[
                    dcc.Tab(label='Overview', value='tab-1', style={'padding': '12px', 'fontWeight': 'bold'}, selected_style={'padding': '12px', 'fontWeight': 'bold', 'borderTop': '3px solid #593196', 'color': '#593196'}),
                    dcc.Tab(label='Network Map', value='tab-2', style={'padding': '12px', 'fontWeight': 'bold'}, selected_style={'padding': '12px', 'fontWeight': 'bold', 'borderTop': '3px solid #593196', 'color': '#593196'}),
                    dcc.Tab(label='Simulation', value='tab-3', style={'padding': '12px', 'fontWeight': 'bold'}, selected_style={'padding': '12px', 'fontWeight': 'bold', 'borderTop': '3px solid #593196', 'color': '#593196'}),
                    dcc.Tab(label='Forecasting', value='tab-4', style={'padding': '12px', 'fontWeight': 'bold'}, selected_style={'padding': '12px', 'fontWeight': 'bold', 'borderTop': '3px solid #593196', 'color': '#593196'}),
                ], colors={"border": "white", "primary": "white", "background": "#f8f9fa"}), 
                width=12
            )
        ], className="mb-4"),

        html.Div(id='tab-content')
    ], fluid=True, className="pb-5") # Padding bottom

], style={'backgroundColor': '#f4f6f9', 'minHeight': '100vh'}) # Background abu-abu muda profesional

# --- 6. CALLBACKS ---
@app.callback(Output('tab-content', 'children'), Input('main-tabs', 'value'))
def render_content(tab):
    if df.empty: return dbc.Alert("Data Error", color="danger")
    
    if tab == 'tab-1':
        return html.Div([
            dbc.Row([
                dbc.Col(create_kpi_card("Total Revenue", f"${total_revenue:,.0f}", "success"), width=4),
                dbc.Col(create_kpi_card("Avg Shipping Cost", f"${avg_shipping_cost:,.2f}", "primary"), width=4),
                dbc.Col(create_kpi_card("Defect Rate", f"{avg_defect_rate:.2f}%", "danger"), width=4),
            ]),
            dbc.Row([
                # Bungkus Grafik dalam Card dengan shadow
                dbc.Col(dbc.Card(dbc.CardBody(dcc.Graph(figure=fig_supplier)), className="shadow-sm border-0"), width=7),
                dbc.Col(dbc.Card(dbc.CardBody(dcc.Graph(figure=fig_transport)), className="shadow-sm border-0"), width=5),
            ])
        ])
    
    elif tab == 'tab-2':
        return html.Div([
            dbc.Row([
                dbc.Col(dbc.Card([
                    dbc.CardHeader("Distribution Network (Hub & Spoke)", className="bg-white font-weight-bold text-primary border-bottom-0"),
                    dbc.CardBody(dcc.Graph(figure=fig_map, style={'height': '600px'}, config={'scrollZoom': True}))
                ], className="shadow-sm border-0"), width=12)
            ])
        ])
    
    elif tab == 'tab-3':
        return html.Div([
            dbc.Row([
                dbc.Col(dbc.Card([
                    dbc.CardHeader("Product Segmentation", className="bg-white font-weight-bold border-bottom-0"),
                    dbc.CardBody(dcc.Graph(figure=fig_cluster))
                ], className="shadow-sm border-0"), width=8),
                
                dbc.Col(dbc.Card([
                    dbc.CardHeader("Cost Simulator", className="bg-primary text-white text-center font-weight-bold"), # Header Biru Solid
                    dbc.CardBody([
                        html.Label("Shipping Time (Days)", className="font-weight-bold text-muted small"),
                        dbc.Input(id="input-shipping-time", type="number", value=5, className="mb-3"),
                        html.Label("Order Quantity (Units)", className="font-weight-bold text-muted small"),
                        dbc.Input(id="input-order-qty", type="number", value=100, className="mb-3"),
                        dbc.Button("Calculate Cost", id="btn-predict", color="primary", className="w-100 shadow-sm"),
                        html.Hr(),
                        html.Div(id="output-prediction", className="text-center mt-3")
                    ])
                ], className="shadow-sm border-0"), width=4)
            ])
        ])
    
    elif tab == 'tab-4':
        content = dbc.Card([
            dbc.CardHeader("Sales Forecasting (ARIMA)", className="bg-white font-weight-bold border-bottom-0"),
            dbc.CardBody(dcc.Graph(figure=fig_forecast))
        ], className="shadow-sm border-0")
        return dbc.Row([dbc.Col(content, width=12)]) if DATA_FORECAST_READY else dbc.Alert("No Forecast Data", color="danger")

@app.callback(Output("output-prediction", "children"), Input("btn-predict", "n_clicks"), [State("input-shipping-time", "value"), State("input-order-qty", "value")])
def predict_cost(n, t, q):
    if n is None: return html.P("Enter values...", className="text-muted small")
    val = model.predict([[t, q]])[0]
    return html.Div([
        html.Small("ESTIMATED COST", className="text-muted font-weight-bold"),
        html.H2(f"${val:,.2f}", className="text-primary font-weight-bold")
    ])

if __name__ == '__main__':
    app.run(debug=True)