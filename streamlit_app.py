import streamlit as st 
import pandas as pd
import numpy as np
from datetime import datetime
import yfinance as yf
import plotly.express as px
import plotly.graph_objects as go

# ✅ Import skfolio instead of pypfopt
from skfolio import Portfolio, Population
from skfolio.optimization import (
    MeanRisk,
    ObjectiveFunction,
    HierarchicalRiskParity,
    RiskBudgeting
)
from skfolio.preprocessing import prices_to_returns
from skfolio import PerfMeasure, RatioMeasure, RiskMeasure
from skfolio.cluster import HierarchicalClustering
from skfolio.prior import EmpiricalPrior
from skfolio.moments import LedoitWolf
from skfolio.model_selection import WalkForward, cross_val_predict
from skfolio.model_selection import CombinatorialPurgedCV

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Setting the page configuration
st.set_page_config(
    page_title="Retirement Portfolio Optimizer (skfolio)",
    page_icon="📈",
    layout="centered",
    initial_sidebar_state="expanded"
)

# Function to fetch historical stock data
@st.cache_data
def get_data(assets, start_date, end_date):
    """Fetch data from Yahoo Finance"""
    df = pd.DataFrame()
    for stock in assets:
        try:
            stock_data = yf.download(stock, start=start_date, end=end_date, auto_adjust=True)
            if 'Close' in stock_data.columns:
                df[stock] = stock_data['Close']
            else:
                st.warning(f"No suitable closing price column found for {stock}")
        except Exception as e:
            st.error(f"Error downloading {stock}: {e}")
    return df

# Utility functions for portfolio analysis
def analyze_allocation_factors(prices_df, selected_assets, weights_dict):
    """
    Analyze factors influencing portfolio allocation decisions
    Uses skfolio's built-in methods for cleaner calculations
    """
    # Convert prices to returns
    returns_df = prices_to_returns(prices_df, log_returns=False)
    
    analysis = pd.DataFrame(index=selected_assets)
    
    # Calculate annualized metrics
    analysis['Average Return (%)'] = returns_df.mean() * 252 * 100
    analysis['Volatility (%)'] = returns_df.std() * np.sqrt(252) * 100
    
    # Sharpe Ratio calculation
    rf_rate = 0.02
    analysis['Sharpe Ratio'] = (
        (analysis['Average Return (%)'] / 100 - rf_rate) / 
        (analysis['Volatility (%)'] / 100)
    )
    
    # Maximum Drawdown
    cumulative_returns = (1 + returns_df).cumprod()
    rolling_max = cumulative_returns.expanding().max()
    drawdown = cumulative_returns / rolling_max - 1
    analysis['Max Drawdown (%)'] = drawdown.min() * 100
    
    # Correlation benefits
    corr_matrix = returns_df.corr()
    avg_correlation = corr_matrix.mean()
    analysis['Correlation Benefit'] = 1 - avg_correlation
    
    # Add allocated weights
    analysis['Allocated Weight (%)'] = [
        weights_dict.get(asset, 0) * 100 for asset in selected_assets
    ]
    
    return analysis

def explain_allocation(analysis_df, asset):
    """Generate data-driven explanations for allocations."""
    weight = analysis_df.loc[asset, 'Allocated Weight (%)']
    
    if weight == 0:
        return f"**{asset} (0% Allocation)**\n\nThe optimizer excluded this asset entirely."
    
    explanation = f"**{asset} ({weight:.1f}% Allocation)**\n\n"
    
    # Individual metrics
    explanation += "### Individual Metrics:\n"
    sharpe = analysis_df.loc[asset, 'Sharpe Ratio']
    vol = analysis_df.loc[asset, 'Volatility (%)']
    
    explanation += f"- Sharpe Ratio: {sharpe:.2f} (Avg: {analysis_df['Sharpe Ratio'].mean():.2f})\n"
    explanation += f"- Volatility: {vol:.1f}% (Avg: {analysis_df['Volatility (%)'].mean():.1f}%)\n"
    
    return explanation

# Sidebar inputs
st.sidebar.subheader("Enter Your Details")
salary = st.sidebar.number_input("Annual Salary ($)", value=50000, step=1000)
age = st.sidebar.number_input("Current Age", value=30, step=1)
retirement_age = st.sidebar.number_input("Desired Retirement Age", value=60, step=1)
savings = st.sidebar.number_input("Current Savings ($)", value=10000, step=500)
desired_amount = st.sidebar.number_input("Desired Amount at Retirement ($)", value=1000000, step=5000)
risk_tolerance = st.sidebar.slider("Risk Tolerance (1 = Low, 5 = Medium, 10 = High)", 1, 10, 5)
start_date = st.sidebar.date_input("Start Date", datetime(2014, 1, 1))
end_date = st.sidebar.date_input("End Date", datetime.today())

# Calculate the investment period
investment_period = int(retirement_age) - int(age)
if investment_period <= 0:
    st.sidebar.error("Retirement age must be greater than current age.")
else:
    # Asset class selection (same as your original)
    asset_classes = {
        "Technology": {
            "High Cap": ["INFY.NS", "TCS.NS", "HCLTECH.NS", "TECHM.NS", "WIPRO.NS", "BSOFT.NS"],
            "Mid Cap": ["LTIM.NS", "KPITTECH.NS", "MPHASIS.NS", "LTTS.NS", "COFORGE.NS"],
            "Low Cap": ["TVSELECT.NS", "VAKRANGEE.NS", "MASTEK.NS", "FSL.NS", "ZENSARTECH.NS"]
        },
        "Healthcare": {
            "High Cap": ["SUNPHARMA.NS", "DRREDDY.NS", "DIVISLAB.NS", "LUPIN.NS", "METROPOLIS.NS"],
            "Mid Cap": ["AUROPHARMA.NS", "ALKEM.NS", "BIOCON.NS", "TORNTPHARM.NS", "IPCALAB.NS"],
            "Low Cap": ["BLISSGVS.NS", "MARKSANS.NS", "KMCSHIL.NS", "SMSLIFE.NS", "INDOCO.NS"]
        },
        "Finance": {
            "High Cap": ["HDFCBANK.NS", "ICICIBANK.NS", "KOTAKBANK.NS", "SBIN.NS", "AXISBANK.NS"],
            "Mid Cap": ["BAJFINANCE.NS", "BANDHANBNK.NS", "CHOLAFIN.NS", "L&TFH.NS", "M&MFIN.NS"],
            "Low Cap": ["AUBANK.NS", "ABFRL.NS", "CGCL.NS", "BHARTIARTL.NS", "IDFC.NS"]
        },
        "Consumer Goods": {
            "High Cap": ["HINDUNILVR.NS", "NESTLEIND.NS", "DABUR.NS", "GODREJCP.NS", "MARICO.NS"],
            "Mid Cap": ["JUBLFOOD.NS", "UBL.NS", "AWL.NS", "BRITANNIA.NS", "COLPAL.NS"],
            "Low Cap": ["VENKEYS.NS", "VADILALIND.NS", "BIKAJI.NS", "VSTIND.NS", "EMAMILTD.NS"]
        },
        "Energy": {
            "High Cap": ["RELIANCE.NS", "ONGC.NS", "IOC.NS", "BPCL.NS", "ATGL.NS"],
            "Mid Cap": ["IGL.NS", "GUJGASLTD.NS", "MGL.NS", "PETRONET.NS", "COALINDIA.NS"],
            "Low Cap": ["MRPL.NS", "GSFC.NS", "IWEL.NS", "NFL.NS", "HINDPETRO.NS"]
        },
        "Industrial": {
            "High Cap": ["LT.NS", "BAJAJ-AUTO.NS", "TITAN.NS", "TATASTEEL.NS", "JSWSTEEL.NS"],
            "Mid Cap": ["SAIL.NS", "VEDL.NS", "ADANIGREEN.NS", "PIDILITIND.NS", "JINDALSTEL.NS"],
            "Low Cap": ["AIAENG.NS", "ATUL.NS", "KSB.NS", "APLAPOLLO.NS", "CROMPTON.NS"]
        }
    }

    # Create asset selection interface
    selected_assets = []
    for asset_class, caps in asset_classes.items():
        for cap, assets in caps.items():
            with st.sidebar.expander(f"{asset_class} ({cap})", expanded=False):
                for asset in assets:
                    selected = st.checkbox(asset, value=False, key=asset)
                    if selected:
                        selected_assets.append(asset)

    # Validation check for minimum asset selection
    if len(selected_assets) < 3:
        st.warning("Please select three or more stocks to proceed")
        st.header("Retirement Goal Portfolio Optimizer", divider='red')
    else:
        # Initialize the main analysis section
        st.title("🎯 Retirement Portfolio Optimizer")
        st.write(f"**Investment Horizon:** {investment_period} years")
        
        # Fetch data
        with st.spinner("Downloading stock data from Yahoo Finance..."):
            prices_df = get_data(selected_assets, start_date=start_date, end_date=end_date)
        
        if prices_df.empty:
            st.error("No data retrieved. Please check your stock selections.")
            st.stop()
        
        # Display stock prices chart
        st.subheader("📊 Stock Price Chart")
        price_chart = px.line(
            prices_df, 
            title="Stock Prices Over Time",
            labels={'value': 'Price', 'variable': 'Stock'}
        )
        st.plotly_chart(price_chart, use_container_width=True)
        st.info("💡 Double click on the legend to isolate a stock")

        # Display stock price data
        with st.expander("📋 View Raw Stock Prices Data"):
            st.dataframe(prices_df)

        # ✅ Convert prices to returns using skfolio
        st.subheader("📈 Return Calculation")
        
        col1, col2 = st.columns(2)
        with col1:
            use_log_returns = st.checkbox(
                "Use Log Returns (Recommended for long-term)", 
                value=True,
                help="Log returns are better for long-term compounding analysis"
            )
        
        returns_df = prices_to_returns(prices_df, log_returns=use_log_returns)
        
        with col2:
            st.metric(
                "Return Type", 
                "Log Returns" if use_log_returns else "Simple Returns"
            )

        # Display basic portfolio statistics
        st.subheader("📊 Equal-Weight Portfolio Statistics")
        
        # Equal weight portfolio
        n_assets = len(selected_assets)
        equal_weights = np.array([1/n_assets] * n_assets)
        
        # Calculate equal-weight portfolio metrics
        portfolio_returns = (returns_df * equal_weights).sum(axis=1)
        annual_return = portfolio_returns.mean() * 252
        annual_volatility = portfolio_returns.std() * np.sqrt(252)
        sharpe_ratio = (annual_return - 0.02) / annual_volatility
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Annual Return", f"{annual_return:.2%}")
        with col2:
            st.metric("Annual Volatility", f"{annual_volatility:.2%}")
        with col3:
            st.metric("Sharpe Ratio", f"{sharpe_ratio:.2f}")

        # Cumulative returns visualization
        st.subheader("📈 Individual Stock Performance")
        
        cumulative_returns = (1 + returns_df).cumprod() - 1
        
        fig_cum_returns = px.line(
            cumulative_returns,
            title="Cumulative Returns of Selected Stocks",
            labels={'value': 'Cumulative Return', 'variable': 'Stock'}
        )
        st.plotly_chart(fig_cum_returns, use_container_width=True)
        
        # Summary statistics
        with st.expander("📊 Individual Stock Statistics"):
            stats_df = pd.DataFrame({
                'Annual Return (%)': returns_df.mean() * 252 * 100,
                'Annual Volatility (%)': returns_df.std() * np.sqrt(252) * 100,
                'Sharpe Ratio': (returns_df.mean() * 252 - 0.02) / (returns_df.std() * np.sqrt(252)),
                'Max Drawdown (%)': ((1 + returns_df).cumprod() / (1 + returns_df).cumprod().expanding().max() - 1).min() * 100
            })
            st.dataframe(stats_df.style.background_gradient(cmap='RdYlGn', subset=['Sharpe Ratio']))

        # Distribution Analysis
        st.subheader("📊 Return Distribution Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            # Returns distribution
            fig_hist_returns = px.histogram(
                returns_df.stack().reset_index(),
                x=0,
                nbins=50,
                title="Distribution of Daily Returns",
                labels={0: 'Daily Return'},
                histnorm='probability density'
            )
            st.plotly_chart(fig_hist_returns, use_container_width=True)
        
        with col2:
            # Volatility by asset
            vol_by_asset = returns_df.std() * np.sqrt(252) * 100
            fig_vol = px.bar(
                x=vol_by_asset.index,
                y=vol_by_asset.values,
                title="Annualized Volatility by Asset",
                labels={'x': 'Asset', 'y': 'Volatility (%)'}
            )
            st.plotly_chart(fig_vol, use_container_width=True)

        # Correlation Analysis
        st.subheader("🔗 Asset Correlation Matrix")
        
        corr_matrix = returns_df.corr()
        
        fig_corr = px.imshow(
            corr_matrix,
            title="Correlation Heatmap of Returns",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
            labels=dict(color="Correlation")
        )
        
        fig_corr.update_traces(
            text=corr_matrix.round(2),
            texttemplate='%{text}'
        )
        
        fig_corr.update_layout(height=600)
        st.plotly_chart(fig_corr, use_container_width=True)
        
        # Correlation insights
        with st.expander("🔍 Correlation Insights"):
            high_corr_pairs = []
            for i in range(len(selected_assets)):
                for j in range(i+1, len(selected_assets)):
                    corr = corr_matrix.iloc[i, j]
                    if abs(corr) > 0.6:
                        high_corr_pairs.append({
                            'Asset 1': selected_assets[i],
                            'Asset 2': selected_assets[j],
                            'Correlation': corr
                        })
            
            if high_corr_pairs:
                corr_df = pd.DataFrame(high_corr_pairs)
                st.dataframe(corr_df.style.background_gradient(
                    cmap='coolwarm',
                    subset=['Correlation'],
                    vmin=-1,
                    vmax=1
                ))
                
                st.write("**Interpretation:**")
                for pair in high_corr_pairs:
                    if pair['Correlation'] > 0.7:
                        st.write(f"⚠️ {pair['Asset 1']} and {pair['Asset 2']}: Strong positive correlation ({pair['Correlation']:.2f}) - May reduce diversification benefits")
                    elif pair['Correlation'] < -0.3:
                        st.write(f"✅ {pair['Asset 1']} and {pair['Asset 2']}: Negative correlation ({pair['Correlation']:.2f}) - Good for diversification")
            else:
                st.success("✅ No strong correlations found - Good diversification potential!")

        # Risk-Return Scatter
        st.subheader("📊 Risk-Return Profile")
        
        risk_return_df = pd.DataFrame({
            'Asset': selected_assets,
            'Return (%)': returns_df.mean() * 252 * 100,
            'Volatility (%)': returns_df.std() * np.sqrt(252) * 100,
            'Sharpe Ratio': (returns_df.mean() * 252 - 0.02) / (returns_df.std() * np.sqrt(252))
        })
        
        fig_scatter = px.scatter(
            risk_return_df,
            x='Volatility (%)',
            y='Return (%)',
            size='Sharpe Ratio',
            color='Sharpe Ratio',
            text='Asset',
            title='Risk-Return Profile of Selected Assets',
            color_continuous_scale='Viridis'
        )
        
        fig_scatter.update_traces(textposition='top center')
        fig_scatter.update_layout(height=600)
        st.plotly_chart(fig_scatter, use_container_width=True)

        # ============================================================================
        # PORTFOLIO OPTIMIZATION SECTION
        # ============================================================================
        
        st.header("🎯 Portfolio Optimization")
        st.write("Using skfolio's advanced optimization algorithms")
        
        # ============================================================================
        # STEP 1: Individual Optimal Portfolios
        # ============================================================================
        
        st.subheader("📊 Individual Optimal Portfolios")
        
        # Optimization parameters
        st.write("**Optimization Settings:**")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            min_weight = st.number_input(
                "Minimum Weight (%)", 
                min_value=0.0, 
                max_value=10.0, 
                value=1.0,
                step=0.5
            ) / 100
        
        with col2:
            max_weight = st.number_input(
                "Maximum Weight (%)", 
                min_value=10.0, 
                max_value=100.0, 
                value=45.0,
                step=5.0
            ) / 100
        
        with col3:
            risk_free_rate = st.number_input(
                "Risk-Free Rate (%)", 
                min_value=0.0, 
                max_value=10.0, 
                value=2.0,
                step=0.5
            ) / 100

        # Progress bar for optimization
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # ============================================================================
        # 1. Minimum Volatility Portfolio
        # ============================================================================
        status_text.text("Optimizing: Minimum Volatility Portfolio...")
        progress_bar.progress(20)
        
        model_min_vol = MeanRisk(
            objective_function=ObjectiveFunction.MINIMIZE_RISK,
            risk_measure=RiskMeasure.STANDARD_DEVIATION,
            min_weights=min_weight,
            max_weights=max_weight,
            risk_free_rate=risk_free_rate,
            prior_estimator=EmpiricalPrior(covariance_estimator=LedoitWolf()),
            portfolio_params=dict(name="Min Volatility")
        )
        
        model_min_vol.fit(returns_df)
        portfolio_min_vol = model_min_vol.predict(returns_df)
        
        # ============================================================================
        # 2. Maximum Return Portfolio
        # ============================================================================
        status_text.text("Optimizing: Maximum Return Portfolio...")
        progress_bar.progress(40)
        
        model_max_return = MeanRisk(
            objective_function=ObjectiveFunction.MAXIMIZE_RETURN,
            risk_measure=RiskMeasure.STANDARD_DEVIATION,
            min_weights=min_weight,
            max_weights=max_weight,
            risk_free_rate=risk_free_rate,
            prior_estimator=EmpiricalPrior(covariance_estimator=LedoitWolf()),
            portfolio_params=dict(name="Max Return")
        )
        
        model_max_return.fit(returns_df)
        portfolio_max_return = model_max_return.predict(returns_df)
        
        # ============================================================================
        # 3. Maximum Sharpe Ratio Portfolio
        # ============================================================================
        status_text.text("Optimizing: Maximum Sharpe Ratio Portfolio...")
        progress_bar.progress(60)
        
        model_max_sharpe = MeanRisk(
            objective_function=ObjectiveFunction.MAXIMIZE_RATIO,
            risk_measure=RiskMeasure.STANDARD_DEVIATION,
            min_weights=min_weight,
            max_weights=max_weight,
            prior_estimator=EmpiricalPrior(covariance_estimator=LedoitWolf()),
            portfolio_params=dict(name="Max Sharpe")
        )
        
        model_max_sharpe.fit(returns_df)
        portfolio_max_sharpe = model_max_sharpe.predict(returns_df)
        
        # ============================================================================
        # 4. Hierarchical Risk Parity (Advanced Diversification)
        # ============================================================================
        status_text.text("Optimizing: Hierarchical Risk Parity Portfolio...")
        progress_bar.progress(80)
        
        try:
            model_hrp = HierarchicalRiskParity(
                portfolio_params=dict(name="HRP")
            )
            model_hrp.fit(returns_df)
            portfolio_hrp = model_hrp.predict(returns_df)
            include_hrp = True
        except Exception as e:
            st.warning(f"HRP optimization skipped: {e}")
            include_hrp = False
        
        progress_bar.progress(100)
        status_text.text("✅ Optimization Complete!")
        
        # ============================================================================
        # Create Population of Portfolios
        # ============================================================================
        
        if include_hrp:
            population = Population([
                portfolio_min_vol, 
                portfolio_max_return, 
                portfolio_max_sharpe,
                portfolio_hrp
            ])
        else:
            population = Population([
                portfolio_min_vol, 
                portfolio_max_return, 
                portfolio_max_sharpe
            ])
        
        # ============================================================================
        # Display Key Portfolio Metrics
        # ============================================================================
        
        st.subheader("📊 Key Portfolio Metrics Comparison")
        
        # Create metrics DataFrame
        metrics_data = []
        for ptf in population:
            metrics_data.append({
                'Portfolio': ptf.name,
                'Annual Return (%)': ptf.annualized_mean * 100,
                'Annual Volatility (%)': ptf.annualized_standard_deviation * 100,
                'Sharpe Ratio': ptf.annualized_sharpe_ratio,
                'Sortino Ratio': ptf.annualized_sortino_ratio,
                'Max Drawdown (%)': ptf.max_drawdown * 100,
                'Calmar Ratio': ptf.calmar_ratio
            })
        
        metrics_df = pd.DataFrame(metrics_data)
        
        # Display with styling
        st.dataframe(
            metrics_df.style.background_gradient(
                cmap='RdYlGn',
                subset=['Sharpe Ratio', 'Sortino Ratio', 'Calmar Ratio']
            ).background_gradient(
                cmap='RdYlGn_r',
                subset=['Annual Volatility (%)', 'Max Drawdown (%)']
            ).format({
                'Annual Return (%)': '{:.2f}',
                'Annual Volatility (%)': '{:.2f}',
                'Sharpe Ratio': '{:.2f}',
                'Sortino Ratio': '{:.2f}',
                'Max Drawdown (%)': '{:.2f}',
                'Calmar Ratio': '{:.5f}'
            }),
            use_container_width=True
        )
        
        # ============================================================================
        # Portfolio Composition Visualization
        # ============================================================================
        
        st.subheader("🥧 Portfolio Compositions")
        
        fig_composition = population.plot_composition()
        st.plotly_chart(fig_composition, use_container_width=True)
        
        # ============================================================================
        # Cumulative Returns Comparison
        # ============================================================================
        
        st.subheader("📈 Cumulative Returns Comparison")
        
        fig_cumulative = population.plot_cumulative_returns()
        st.plotly_chart(fig_cumulative, use_container_width=True)
        
        # ============================================================================
        # Individual Portfolio Details
        # ============================================================================
        
        st.subheader("🔍 Detailed Portfolio Analysis")
        # st.write(dir(ptf))
        
        for ptf in population:
            with st.expander(f"📊 {ptf.name} Portfolio Details"):

                st.write(ptf.summary())

                col1, col2 = st.columns(2)                
                with col1:
                    st.write("**Performance Metrics:**")
                    st.metric("Annual Return", f"{ptf.annualized_mean*100:.2f}%")
                    st.metric("Annual Volatility", f"{ptf.annualized_standard_deviation*100:.2f}%")
                    st.metric("Sharpe Ratio", f"{ptf.annualized_sharpe_ratio:.2f}")
                    st.metric("Sortino Ratio", f"{ptf.annualized_sortino_ratio:.2f}")
                
                with col2:
                    st.write("**Risk Metrics:**")
                    st.metric("Max Drawdown", f"{ptf.max_drawdown*100:.2f}%")
                    st.metric("Calmar Ratio", f"{ptf.calmar_ratio:.5f}")
                
                # Portfolio weights
                st.write("**Portfolio Weights:**")
                weights_df = pd.DataFrame({
                    'Asset': selected_assets,
                    'Weight (%)': ptf.weights * 100
                }).sort_values('Weight (%)', ascending=False)
                
                # Filter out zero weights
                weights_df = weights_df[weights_df['Weight (%)'] > 0.1]
                
                st.dataframe(
                    weights_df.style.background_gradient(cmap='Blues', subset=['Weight (%)']),
                    use_container_width=True
                )
                
                # Donut chart
                fig_donut = go.Figure(data=[go.Pie(
                    labels=weights_df['Asset'],
                    values=weights_df['Weight (%)'],
                    hole=0.4,
                    textinfo='label+percent',
                    textposition='outside'
                )])
                
                fig_donut.update_layout(
                    title=f"{ptf.name} - Asset Allocation",
                    height=500,
                    showlegend=True
                )
                
                st.plotly_chart(fig_donut, use_container_width=True)
                
                # Allocation explanations
                st.write("**Allocation Rationale:**")
                weights_dict = dict(zip(selected_assets, ptf.weights))
                analysis_df = analyze_allocation_factors(prices_df, selected_assets, weights_dict)
                
                for asset in weights_df['Asset']:
                    st.markdown(f"**{asset} ({weights_dict[asset]*100:.1f}% allocation)**")
                    st.markdown(explain_allocation(analysis_df, asset))
                    st.markdown("---")

        # ============================================================================
        # EFFICIENT FRONTIER
        # ============================================================================
        
        st.header("🎯 Efficient Frontier Analysis")
        st.write("Exploring the optimal risk-return trade-offs")
        
        # User controls for efficient frontier
        col1, col2 = st.columns(2)
        
        with col1:
            n_frontier_portfolios = st.slider(
                "Number of Frontier Portfolios",
                min_value=20,
                max_value=200,
                value=100,
                step=10,
                help="More portfolios = smoother frontier curve"
            )
        
        with col2:
            frontier_risk_measure = st.selectbox(
                "Risk Measure",
                options=[
                    RiskMeasure.STANDARD_DEVIATION,
                    RiskMeasure.CVAR,
                    RiskMeasure.MAX_DRAWDOWN
                ],
                format_func=lambda x: {
                    RiskMeasure.STANDARD_DEVIATION: "Standard Deviation (Volatility)",
                    RiskMeasure.CVAR: "Conditional Value at Risk (CVaR)",
                    RiskMeasure.MAX_DRAWDOWN: "Maximum Drawdown"
                }[x],
                index=0
            )
        
        # Generate Efficient Frontier
        with st.spinner("Generating Efficient Frontier..."):
            model_ef = MeanRisk(
                efficient_frontier_size=n_frontier_portfolios,
                risk_measure=frontier_risk_measure,
                min_weights=min_weight,
                risk_free_rate=risk_free_rate,
                prior_estimator=EmpiricalPrior(covariance_estimator=LedoitWolf()),
                max_weights=max_weight
            )
            
            model_ef.fit(returns_df)
            efficient_frontier = model_ef.predict(returns_df)
        
        st.success(f"✅ Generated {len(efficient_frontier)} optimal portfolios")
        
        # ============================================================================
        # Interactive Efficient Frontier Plot
        # ============================================================================
        
        st.subheader("📊 Interactive Efficient Frontier")
        
        # Choose measures for visualization
        col1, col2, col3 = st.columns(3)
        
        with col1:
            x_measure = st.selectbox(
                "X-axis (Risk)",
                options=[
                    RiskMeasure.ANNUALIZED_VARIANCE,
                    RiskMeasure.ANNUALIZED_STANDARD_DEVIATION,
                    RiskMeasure.MAX_DRAWDOWN
                ],
                format_func=lambda x: {
                    RiskMeasure.ANNUALIZED_VARIANCE: "Annualized Variance",
                    RiskMeasure.ANNUALIZED_STANDARD_DEVIATION: "Annualized Volatility",
                    RiskMeasure.MAX_DRAWDOWN: "Max Drawdown"
                }[x],
                index=1
            )
        
        with col2:
            y_measure = st.selectbox(
                "Y-axis (Return)",
                options=[PerfMeasure.ANNUALIZED_MEAN],
                format_func=lambda x: "Annualized Return",
                index=0
            )
        
        with col3:
            color_measure = st.selectbox(
                "Color (Performance)",
                options=[
                    RatioMeasure.ANNUALIZED_SHARPE_RATIO,
                    RatioMeasure.ANNUALIZED_SORTINO_RATIO,
                    RatioMeasure.CALMAR_RATIO
                ],
                format_func=lambda x: {
                    RatioMeasure.ANNUALIZED_SHARPE_RATIO: "Sharpe Ratio",
                    RatioMeasure.ANNUALIZED_SORTINO_RATIO: "Sortino Ratio",
                    RatioMeasure.CALMAR_RATIO: "Calmar Ratio"
                }[x],
                index=0
            )
        
        # Generate plot
        fig_ef = efficient_frontier.plot_measures(
            x=x_measure,
            y=y_measure,
            color_scale=color_measure,
            hover_measures=[
                RiskMeasure.MAX_DRAWDOWN,
                RatioMeasure.ANNUALIZED_SORTINO_RATIO,
                RiskMeasure.WORST_REALIZATION,
                RiskMeasure.CVAR
            ]
        )
        
        fig_ef.update_layout(height=700)
        st.plotly_chart(fig_ef, use_container_width=True)
        
        st.info("💡 **Tip:** Hover over points to see detailed metrics. Portfolios on the upper-left are most efficient (higher return for given risk).")
        
        # ============================================================================
        # Portfolio Composition Along Frontier
        # ============================================================================
        
        st.subheader("🎨 Portfolio Composition Evolution")
        
        fig_composition_ef = efficient_frontier.plot_composition()
        fig_composition_ef.update_layout(height=600)
        st.plotly_chart(fig_composition_ef, use_container_width=True)
        
        st.write("""
        **Interpretation:**
        - **Left side (low risk):** More diversified, conservative allocations
        - **Right side (high risk):** More concentrated in high-return assets
        - Watch how asset weights change along the frontier
        """)
        
        # ============================================================================
        # Select Specific Portfolio from Frontier
        # ============================================================================
        
        st.subheader("🎯 Explore Specific Frontier Portfolio")
        
        # Create slider to select portfolio
        portfolio_index = st.slider(
            'Select Portfolio from Efficient Frontier',
            min_value=0,
            max_value=len(efficient_frontier) - 1,
            value=len(efficient_frontier) // 2,
            step=1,
            help="Slide to explore different risk-return combinations"
        )
        
        selected_portfolio = efficient_frontier[portfolio_index]
        
        # Display selected portfolio metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "Annual Return",
                f"{selected_portfolio.annualized_mean*100:.2f}%"
            )
        
        with col2:
            st.metric(
                "Annual Volatility",
                f"{selected_portfolio.annualized_standard_deviation*100:.2f}%"
            )
        
        with col3:
            st.metric(
                "Sharpe Ratio",
                f"{selected_portfolio.annualized_sharpe_ratio:.2f}"
            )
        
        with col4:
            st.metric(
                "Max Drawdown",
                f"{selected_portfolio.max_drawdown*100:.2f}%"
            )
        
        # Show composition
        col1, col2 = st.columns(2)
        
        with col1:
            # Weights table
            selected_weights_df = pd.DataFrame({
                'Asset': selected_assets,
                'Weight (%)': selected_portfolio.weights * 100
            }).sort_values('Weight (%)', ascending=False)
            
            # Filter significant weights
            selected_weights_df = selected_weights_df[selected_weights_df['Weight (%)'] > 0.5]
            
            st.dataframe(
                selected_weights_df.style.background_gradient(
                    cmap='Greens',
                    subset=['Weight (%)']
                ),
                use_container_width=True
            )
        
        with col2:
            # Donut chart
            fig_selected = go.Figure(data=[go.Pie(
                labels=selected_weights_df['Asset'],
                values=selected_weights_df['Weight (%)'],
                hole=0.4,
                textinfo='label+percent'
            )])
            
            fig_selected.update_layout(
                title=f"Selected Portfolio Allocation",
                height=400
            )
            
            st.plotly_chart(fig_selected, use_container_width=True)
        
        # ============================================================================
        # CLUSTERING ANALYSIS
        # ============================================================================
        
        st.header("🔬 Portfolio Clustering Analysis")
        st.write("Group similar portfolios to identify distinct risk-return strategies")
        
        # Clustering controls
        col1, col2 = st.columns(2)
        
        with col1:
            n_clusters = st.slider(
                "Number of Clusters",
                min_value=2,
                max_value=5,
                value=3,
                help="Number of distinct portfolio strategies to identify"
            )
        
        with col2:
            clustering_features = st.multiselect(
                "Clustering Features",
                options=["Risk", "Return", "Sharpe Ratio"],
                default=["Risk", "Return"],
                help="Metrics used to group portfolios"
            )
        
        if len(clustering_features) < 2:
            st.warning("Please select at least 2 features for clustering")
        else:
            # Extract features for clustering
            feature_data = []
            for ptf in efficient_frontier:
                features = []
                if "Risk" in clustering_features:
                    features.append(ptf.annualized_standard_deviation * 100)
                if "Return" in clustering_features:
                    features.append(ptf.annualized_mean * 100)
                if "Sharpe Ratio" in clustering_features:
                    features.append(ptf.annualized_sharpe_ratio)
                feature_data.append(features)
            
            X = np.array(feature_data)

            # scaler = StandardScaler()
            # X_scaled = scaler.fit_transform(X)
            
            # Perform K-means clustering
            kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(X)
            
            # Create DataFrame with cluster info
            cluster_df = pd.DataFrame({
                'Portfolio': range(len(efficient_frontier)),
                'Return (%)': [ptf.annualized_mean * 100 for ptf in efficient_frontier],
                'Risk (%)': [ptf.annualized_standard_deviation * 100 for ptf in efficient_frontier],
                'Sharpe Ratio': [ptf.annualized_sharpe_ratio for ptf in efficient_frontier],
                'Cluster': cluster_labels
            })
            
            # Marker size must be positive: shift Sharpe so the smallest value becomes 0.1
            sharpe_for_size = cluster_df['Sharpe Ratio'].fillna(0)
            cluster_df['Marker Size'] = sharpe_for_size - sharpe_for_size.min() + 0.1

            # Visualize clusters
            fig_clusters = px.scatter(
                cluster_df,
                x='Risk (%)',
                y='Return (%)',
                color='Cluster',
                size='Marker Size',
                title='Portfolio Clusters',
                hover_data=['Portfolio', 'Sharpe Ratio'],
                color_continuous_scale='Viridis'
            )
            
            # Add cluster centroids
            centroids = kmeans.cluster_centers_
            if "Risk" in clustering_features and "Return" in clustering_features:
                risk_idx = clustering_features.index("Risk")
                return_idx = clustering_features.index("Return")
                
                fig_clusters.add_trace(go.Scatter(
                    x=centroids[:, risk_idx],
                    y=centroids[:, return_idx],
                    mode='markers',
                    marker=dict(
                        symbol='x',
                        size=15,
                        color='red',
                        line=dict(width=2, color='black')
                    ),
                    name='Cluster Centers',
                    showlegend=True
                ))
            
            fig_clusters.update_layout(height=600)
            st.plotly_chart(fig_clusters, use_container_width=True)
            
            # ========================================================================
            # Optimal Portfolio from Each Cluster
            # ========================================================================
            
            st.subheader("🎯 Representative Portfolios from Each Cluster")
            
            cluster_representatives = []
            
            for cluster_id in range(n_clusters):
                # Get portfolios in this cluster
                cluster_portfolios = cluster_df[cluster_df['Cluster'] == cluster_id]
                
                # Find portfolio with highest Sharpe ratio in cluster
                best_idx = cluster_portfolios['Sharpe Ratio'].idxmax()
                best_portfolio = efficient_frontier[best_idx]
                
                cluster_representatives.append({
                    'Cluster': cluster_id,
                    'Portfolio': best_portfolio,
                    'Index': best_idx
                })
            
            # Display cluster representatives
            cluster_metrics = []
            for rep in cluster_representatives:
                ptf = rep['Portfolio']
                cluster_metrics.append({
                    'Cluster': f"Cluster {rep['Cluster']}",
                    'Annual Return (%)': ptf.annualized_mean * 100,
                    'Annual Risk (%)': ptf.annualized_standard_deviation * 100,
                    'Sharpe Ratio': ptf.annualized_sharpe_ratio,
                    'Max Drawdown (%)': ptf.max_drawdown * 100
                })
            
            cluster_metrics_df = pd.DataFrame(cluster_metrics)
            
            st.dataframe(
                cluster_metrics_df.style.background_gradient(
                    cmap='RdYlGn',
                    subset=['Sharpe Ratio']
                ).format({
                    'Annual Return (%)': '{:.2f}',
                    'Annual Risk (%)': '{:.2f}',
                    'Sharpe Ratio': '{:.2f}',
                    'Max Drawdown (%)': '{:.2f}'
                }),
                use_container_width=True
            )

            # ============================================================================
        # RISK-ADJUSTED PORTFOLIO SELECTION
        # ============================================================================
        
        st.header("🎯 Your Personalized Portfolio")
        st.write(f"Based on your risk tolerance: **{risk_tolerance}/10** and **{investment_period} years** to retirement")
        
        # ============================================================================
        # Select Portfolio Based on Risk Tolerance
        # ============================================================================
        
        with st.spinner("Calculating your optimal portfolio..."):
            
            if risk_tolerance <= 3:
                # Conservative: Minimize risk
                st.info("🛡️ **Conservative Strategy**: Focus on capital preservation")
                
                model_personal = MeanRisk(
                    objective_function=ObjectiveFunction.MINIMIZE_RISK,
                    risk_measure=RiskMeasure.CDAR,  # Conditional Drawdown at Risk
                    min_weights=min_weight,
                    max_weights=max_weight,
                    prior_estimator=EmpiricalPrior(covariance_estimator=LedoitWolf()),
                    risk_free_rate=risk_free_rate,
                    portfolio_params=dict(name="Your Conservative Portfolio")
                )
                
            elif risk_tolerance >= 8:
                # Aggressive: Maximize Sharpe ratio
                st.info("🚀 **Aggressive Strategy**: Focus on maximizing risk-adjusted returns")
                
                model_personal = MeanRisk(
                    objective_function=ObjectiveFunction.MAXIMIZE_RATIO,
                    risk_measure=RiskMeasure.STANDARD_DEVIATION,
                    min_weights=min_weight,
                    max_weights=max_weight,
                    risk_free_rate=risk_free_rate,
                    prior_estimator=EmpiricalPrior(covariance_estimator=LedoitWolf()),
                    portfolio_params=dict(name="Your Aggressive Portfolio")
                )
                
            else:
                # Moderate: Target specific risk level
                st.info("⚖️ **Balanced Strategy**: Targeting optimal risk-return balance")
                
                # Calculate target volatility based on risk tolerance
                min_vol = efficient_frontier[0].annualized_standard_deviation
                max_vol = efficient_frontier[-1].annualized_standard_deviation
                
                # Scale risk tolerance (3 to 8 maps linearly along frontier)
                risk_scale = (risk_tolerance - 3) / 5
                target_vol = min_vol + (max_vol - min_vol) * risk_scale
                
                st.write(f"Target Volatility: {target_vol*100:.2f}%")
                
                model_personal = MeanRisk(
                    objective_function=ObjectiveFunction.MAXIMIZE_RETURN, 
                    risk_measure=RiskMeasure.STANDARD_DEVIATION,
                    max_standard_deviation=target_vol, 
                    min_weights=min_weight,
                    max_weights=max_weight,
                    risk_free_rate=risk_free_rate,
                    prior_estimator=EmpiricalPrior(covariance_estimator=LedoitWolf()),
                    portfolio_params=dict(name=f"Your Balanced Portfolio (Target Vol: {target_vol*100:.1f}%)")
                )
            
            # Fit and predict
            model_personal.fit(returns_df)
            personal_portfolio = model_personal.predict(returns_df)
        
        st.success("✅ Your personalized portfolio is ready!")
        
        # ============================================================================
        # Display Personal Portfolio
        # ============================================================================
        
        st.subheader("📊 Your Portfolio Details")
        
        # Key metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric(
                "Expected Annual Return",
                f"{personal_portfolio.annualized_mean*100:.2f}%",
                help="Historical average annual return"
            )
        
        with col2:
            st.metric(
                "Annual Volatility",
                f"{personal_portfolio.annualized_standard_deviation*100:.2f}%",
                help="Annual risk (standard deviation)"
            )
        
        with col3:
            st.metric(
                "Sharpe Ratio",
                f"{personal_portfolio.annualized_sharpe_ratio:.2f}",
                help="Risk-adjusted return measure"
            )
        
        with col4:
            st.metric(
                "Max Drawdown",
                f"{personal_portfolio.max_drawdown*100:.2f}%",
                help="Worst peak-to-trough decline"
            )

        st.write(personal_portfolio.summary())
        
        # Additional risk metrics
        with st.expander("📊 Additional Risk Metrics"):
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Sortino Ratio", f"{personal_portfolio.annualized_sortino_ratio:.2f}")
                st.metric("Calmar Ratio", f"{personal_portfolio.calmar_ratio:.5f}")
            
            with col2:
                st.metric("VaR (95%)", f"{personal_portfolio.value_at_risk*100:.2f}%")
                st.metric("CVaR (95%)", f"{personal_portfolio.cvar*100:.2f}%")
            
            with col3:
                st.metric("Variance", f"{personal_portfolio.variance:.5f}")
                st.metric("Worst Realization", f"{personal_portfolio.worst_realization*100:.2f}%")
        
        # ============================================================================
        # Portfolio Allocation
        # ============================================================================
        
        st.subheader("💼 Your Asset Allocation")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            # Weights table
            personal_weights_df = pd.DataFrame({
                'Asset': selected_assets,
                'Weight (%)': personal_portfolio.weights * 100,
                'Amount ($)': personal_portfolio.weights * savings
            }).sort_values('Weight (%)', ascending=False)
            
            # Filter significant weights
            personal_weights_df = personal_weights_df[personal_weights_df['Weight (%)'] > 0.5]
            
            st.dataframe(
                personal_weights_df.style.background_gradient(
                    cmap='Blues',
                    subset=['Weight (%)']
                ).format({
                    'Weight (%)': '{:.2f}',
                    'Amount ($)': '${:,.0f}'
                }),
                use_container_width=True
            )
            
            # Download button for weights
            csv = personal_weights_df.to_csv(index=False)
            st.download_button(
                label="📥 Download Allocation",
                data=csv,
                file_name="my_portfolio_allocation.csv",
                mime="text/csv"
            )
        
        with col2:
            # Pie chart
            fig_personal = go.Figure(data=[go.Pie(
                labels=personal_weights_df['Asset'],
                values=personal_weights_df['Weight (%)'],
                hole=0.4,
                textinfo='label+percent',
                textposition='outside',
                marker=dict(
                    colors=px.colors.sequential.Blues_r
                )
            )])
            
            fig_personal.update_layout(
                title="Your Portfolio Allocation",
                height=500,
                showlegend=True,
                annotations=[dict(
                    text=f'${savings:,.0f}',
                    x=0.5, y=0.5,
                    font_size=16,
                    showarrow=False
                )]
            )
            
            st.plotly_chart(fig_personal, use_container_width=True)
        
        # ============================================================================
        # Allocation Rationale
        # ============================================================================
        
        st.subheader("🔍 Why This Allocation?")
        
        personal_weights_dict = dict(zip(selected_assets, personal_portfolio.weights))
        personal_analysis = analyze_allocation_factors(prices_df, selected_assets, personal_weights_dict)
        
        for asset in personal_weights_df['Asset']:
            weight_pct = personal_weights_dict[asset] * 100
            if weight_pct > 0.5:
                with st.expander(f"📊 {asset} ({weight_pct:.1f}% allocation)"):
                    st.markdown(explain_allocation(personal_analysis, asset))
        
        # ============================================================================
        # GLIDE PATH / TARGET DATE STRATEGY
        # ============================================================================
        
        st.header("🛤️ Retirement Glide Path")
        st.write("See how your portfolio allocation should evolve as you approach retirement")
        
        # Glide path controls
        col1, col2 = st.columns(2)
        
        with col1:
            glide_path_enabled = st.checkbox(
                "Enable Automatic Rebalancing",
                value=True,
                help="Automatically shift to conservative assets as you age"
            )
        
        with col2:
            rebalance_frequency = st.selectbox(
                "Rebalancing Strategy",
                options=["Gradual (Every 3 years)", "Moderate (Every 5 years)", "Conservative (Every 7 years)"],
                index=1
            )
        
        if glide_path_enabled:
            
            # Extract rebalance period
            rebalance_period = {
                "Gradual (Every 3 years)": 3,
                "Moderate (Every 5 years)": 5,
                "Conservative (Every 7 years)": 7
            }[rebalance_frequency]

            # ============================================================================
            # OUT-OF-SAMPLE VALIDATION (NEW SECTION)
            # ============================================================================

            st.header("🔬 Portfolio Validation (Walk-Forward Analysis)")
            st.write("Test how your portfolio would have performed in real-time")

            with st.expander("🧪 Run Walk-Forward Backtesting", expanded=False):
                
                st.write("""
                **What is Walk-Forward?**
                - Trains the optimizer on past data
                - Tests on future unseen data
                - Rolls forward through time
                - Shows realistic out-of-sample performance
                """)
                
                col1, col2 = st.columns(2)
                
                with col1:
                    train_years = st.slider("Training Period (years)", 2, 8, 3, key="wf_train")
                with col2:
                    test_years = st.slider("Testing Period (years)", 1, 3, 1, key="wf_test")
                
                if st.button("🚀 Run Validation"):
                    
                    with st.spinner("Running walk-forward validation..."):
                        
                        
                        
                        # Create walk-forward cross-validator
                        cv = WalkForward(
                            train_size=252 * train_years,
                            test_size=252 * test_years
                        )
                        
                        # Run validation
                        try:
                            pred = cross_val_predict(
                                model_personal,
                                returns_df,
                                cv=cv
                            )
                            
                            st.success(f"✅ Validation complete: Tested on {len(pred)} periods")
                            
                            # Compare in-sample vs out-of-sample
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                st.write("**In-Sample (Training Data):**")
                                st.metric("Expected Return", f"{personal_portfolio.annualized_mean*100:.2f}%")
                                st.metric("Expected Volatility", f"{personal_portfolio.annualized_standard_deviation*100:.2f}%")
                                st.metric("Expected Sharpe", f"{personal_portfolio.annualized_sharpe_ratio:.2f}")
                            
                            with col2:
                                st.write("**Out-of-Sample (Actual Results):**")
                                st.metric("Realized Return", f"{pred.annualized_mean*100:.2f}%")
                                st.metric("Realized Volatility", f"{pred.annualized_standard_deviation*100:.2f}%")
                                st.metric("Realized Sharpe", f"{pred.annualized_sharpe_ratio:.2f}")
                            
                            # Reality check
                            performance_gap = pred.annualized_sharpe_ratio - personal_portfolio.annualized_sharpe_ratio
                            
                            if performance_gap < -0.3:
                                st.error("""
                                ❌ **Significant Out-of-Sample Degradation**
                                
                                Your portfolio performed much worse on unseen data. This suggests:
                                - Overfitting to historical data
                                - Unstable optimization
                                - Consider using more robust methods (HRP, Risk Budgeting)
                                """)
                            elif performance_gap > 0.1:
                                st.success("✅ Portfolio performs well out-of-sample!")
                            else:
                                st.info("ℹ️ Modest out-of-sample degradation (expected)")
                            
                        except Exception as e:
                            st.error(f"Walk-forward validation failed: {e}")
                            st.info("This might be due to insufficient data for the selected train/test periods.")
            
            # ========================================================================
            # Generate Glide Path Portfolios
            # ========================================================================
            
            with st.spinner("Generating glide path strategy..."):
                
                glide_path_data = []
                current_weights = personal_weights_dict.copy()
                
                # Calculate volatility of each asset
                asset_volatilities = returns_df.std() * np.sqrt(252)
                
                for year in range(0, investment_period + 1, rebalance_period):
                    
                    # Calculate time factor (0 to 1, where 1 is retirement)
                    time_factor = year / investment_period
                    
                    # Adjust risk tolerance based on time to retirement
                    # Start aggressive, become conservative
                    adjusted_risk_tolerance = risk_tolerance * (1 - time_factor * 0.6)
                    
                    # Reoptimize portfolio for current life stage
                    if adjusted_risk_tolerance <= 3:
                        obj_func = ObjectiveFunction.MINIMIZE_RISK
                        risk_meas = RiskMeasure.CDAR
                    elif adjusted_risk_tolerance >= 7:
                        obj_func = ObjectiveFunction.MAXIMIZE_RATIO
                        risk_meas = RiskMeasure.STANDARD_DEVIATION
                    else:
                        obj_func = ObjectiveFunction.MINIMIZE_RISK
                        risk_meas = RiskMeasure.STANDARD_DEVIATION
                    
                    # Create model for this life stage
                    model_stage = MeanRisk(
                        objective_function=obj_func,
                        risk_measure=risk_meas,
                        min_weights=min_weight,
                        max_weights=max_weight * (1.5 - time_factor * 0.5),  # Reduce concentration over time
                        prior_estimator=EmpiricalPrior(covariance_estimator=LedoitWolf()),
                        risk_free_rate=risk_free_rate,
                        portfolio_params=dict(name=f"Year {year}")
                    )
                    
                    model_stage.fit(returns_df)
                    stage_portfolio = model_stage.predict(returns_df)
                    
                    # Calculate projected value
                    if year == 0:
                        projected_value = savings
                    else:
                        years_elapsed = year - glide_path_data[-1]['Year']
                        annual_return = glide_path_data[-1]['Annual Return']
                        projected_value = glide_path_data[-1]['Projected Value'] * (1 + annual_return) ** years_elapsed
                    
                    # Store data
                    glide_path_data.append({
                        'Year': year,
                        'Age': age + year,
                        'Weights': dict(zip(selected_assets, stage_portfolio.weights)),
                        'Annual Return': stage_portfolio.annualized_mean,
                        'Annual Volatility': stage_portfolio.annualized_standard_deviation,
                        'Sharpe Ratio': stage_portfolio.annualized_sharpe_ratio,
                        'Max Drawdown': stage_portfolio.max_drawdown,
                        'Projected Value': projected_value,
                        'Risk Tolerance': adjusted_risk_tolerance
                    })
            
            st.success(f"✅ Generated glide path with {len(glide_path_data)} rebalancing points")
            
            # ========================================================================
            # Visualize Glide Path
            # ========================================================================
            
            st.subheader("📊 Glide Path Visualization")
            
            # Create tabs for different views
            tab1, tab2, tab3, tab4 = st.tabs([
                "🎯 Allocation Evolution",
                "📈 Risk-Return Path",
                "💰 Value Projection",
                "📋 Detailed Timeline"
            ])
            
            with tab1:
                st.write("**How your asset allocation changes over time:**")
                
                # Prepare data for stacked area chart
                allocation_over_time = []
                for data_point in glide_path_data:
                    row = {'Year': data_point['Year'], 'Age': data_point['Age']}
                    row.update({asset: data_point['Weights'].get(asset, 0) * 100 
                               for asset in selected_assets})
                    allocation_over_time.append(row)
                
                allocation_df = pd.DataFrame(allocation_over_time)
                
                # Create stacked area chart
                fig_allocation = go.Figure()
                
                for asset in selected_assets:
                    if allocation_df[asset].max() > 0.5:  # Only show significant allocations
                        fig_allocation.add_trace(go.Scatter(
                            x=allocation_df['Age'],
                            y=allocation_df[asset],
                            mode='lines',
                            name=asset,
                            stackgroup='one',
                            fillcolor=px.colors.qualitative.Plotly[selected_assets.index(asset) % len(px.colors.qualitative.Plotly)]
                        ))
                
                fig_allocation.update_layout(
                    title="Portfolio Allocation Evolution",
                    xaxis_title="Age",
                    yaxis_title="Allocation (%)",
                    hovermode='x unified',
                    height=500
                )
                
                st.plotly_chart(fig_allocation, use_container_width=True)
                
                # Interactive year selector
                selected_glide_year = st.select_slider(
                    "Select a year to see detailed allocation:",
                    options=[d['Year'] for d in glide_path_data],
                    format_func=lambda x: f"Year {x} (Age {age + x})"
                )
                
                selected_glide_data = next(d for d in glide_path_data if d['Year'] == selected_glide_year)
                
                col1, col2 = st.columns(2)
                
                with col1:
                    # Metrics for selected year
                    st.write(f"**Year {selected_glide_year} (Age {selected_glide_data['Age']}) Metrics:**")
                    st.metric("Annual Return", f"{selected_glide_data['Annual Return']*100:.2f}%")
                    st.metric("Annual Volatility", f"{selected_glide_data['Annual Volatility']*100:.2f}%")
                    st.metric("Sharpe Ratio", f"{selected_glide_data['Sharpe Ratio']:.2f}")
                    st.metric("Projected Value", f"${selected_glide_data['Projected Value']:,.0f}")
                
                with col2:
                    # Donut chart for selected year
                    year_weights = {k: v for k, v in selected_glide_data['Weights'].items() if v > 0.005}
                    
                    fig_year_donut = go.Figure(data=[go.Pie(
                        labels=list(year_weights.keys()),
                        values=[v * 100 for v in year_weights.values()],
                        hole=0.4,
                        textinfo='label+percent'
                    )])
                    
                    fig_year_donut.update_layout(
                        title=f"Allocation at Year {selected_glide_year}",
                        height=400
                    )
                    
                    st.plotly_chart(fig_year_donut, use_container_width=True)
            
            with tab2:
                st.write("**3D Visualization of Your Portfolio Evolution:**")
                
                path_df = pd.DataFrame([{
                    'Year': d['Year'],
                    'Age': d['Age'],
                    'Return (%)': d['Annual Return'] * 100,
                    'Risk (%)': d['Annual Volatility'] * 100,
                    'Sharpe Ratio': d['Sharpe Ratio'],
                    'Portfolio Value ($)': d['Projected Value'],
                    'CAGR (%)': ((d['Projected Value'] / savings) ** (1 / d['Year']) - 1) * 100 if d['Year'] > 0 else 0
                } for d in glide_path_data])
                
                # Create 3D scatter
                fig_3d = go.Figure(data=[go.Scatter3d(
                    x=path_df['Risk (%)'],
                    y=path_df['Return (%)'],
                    z=path_df['Year'],
                    mode='lines+markers',
                    marker=dict(
                        size=8,
                        color=path_df['Sharpe Ratio'],
                        colorscale='Viridis',
                        colorbar=dict(title="Sharpe<br>Ratio"),
                        showscale=True,
                        line=dict(width=0.5, color='white')
                    ),
                    line=dict(color='darkblue', width=4),
                    text=path_df['Age'],
                    hovertemplate=(
                        "<b>Age %{text}</b><br>" +
                        "Year: %{z}<br>" +
                        "Risk: %{x:.1f}%<br>" +
                        "Return: %{y:.1f}%<br>" +
                        "Portfolio: $%{customdata:,.0f}<br>" +
                        "<extra></extra>"
                    ),
                    customdata=path_df['Portfolio Value ($)']
                )])
                
                fig_3d.update_layout(
                    title="Portfolio Evolution in 3D: Risk × Return × Time",
                    scene=dict(
                        xaxis_title='Risk (%)',
                        yaxis_title='Return (%)',
                        zaxis_title='Years to Retirement',
                        camera=dict(
                            eye=dict(x=1.5, y=1.5, z=1.3)
                        )
                    ),
                    height=700
                )
                
                st.plotly_chart(fig_3d, use_container_width=True)
                st.info("💡 **Tip:** Click and drag to rotate the 3D view!")
            
            with tab3:
                st.write("**Projected portfolio value at different life stages:**")
                
                # Value projection chart
                fig_value = px.line(
                    path_df,
                    x='Age',
                    y='Portfolio Value ($)',
                    title='Projected Portfolio Value',
                    markers=True
                )
                
                # Add retirement goal line
                fig_value.add_hline(
                    y=desired_amount,
                    line_dash="dash",
                    line_color="red",
                    annotation_text=f"Goal: ${desired_amount:,.0f}",
                    annotation_position="right"
                )
                
                fig_value.update_layout(
                    yaxis_tickprefix='$',
                    yaxis_tickformat=',.',
                    height=500
                )
                
                st.plotly_chart(fig_value, use_container_width=True)
                
                # Goal achievement analysis
                final_value = path_df['Portfolio Value ($)'].iloc[-1]
                goal_achievement = (final_value / desired_amount) * 100
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric(
                        "Projected Final Value",
                        f"${final_value:,.0f}",
                        delta=f"${final_value - desired_amount:,.0f}"
                    )
                
                with col2:
                    st.metric(
                        "Goal Achievement",
                        f"{goal_achievement:.1f}%",
                        delta=f"{goal_achievement - 100:.1f}%"
                    )
                
                with col3:
                    avg_annual_return = path_df[path_df['Year'] > 0]['Return (%)'].mean()
                    st.metric(
                        "Avg Annual Return",
                        f"{avg_annual_return:.2f}%"
                    )
                
                # Goal achievement message
                if goal_achievement >= 100:
                    st.success(f"🎉 **Great news!** Based on historical returns, you're projected to exceed your retirement goal by ${final_value - desired_amount:,.0f}!")
                elif goal_achievement >= 80:
                    st.warning(f"⚠️ **Close, but not quite.** You're projected to reach {goal_achievement:.1f}% of your goal. Consider increasing contributions or adjusting your risk tolerance.")
                else:
                    st.error(f"❌ **Goal at risk.** You're projected to reach only {goal_achievement:.1f}% of your goal. Consider: increasing savings, extending retirement age, or adjusting expectations.")
                
                st.subheader("🎲 Monte Carlo Simulation")
                # Monte Carlo confidence intervals (simplified)
                n_simulations = st.slider("Number of Simulations", 100, 5000, 1000)
    
                if st.button("Run Monte Carlo Simulation"):
                    with st.spinner(f"Running {n_simulations} simulations..."):
                        
                        # Generate random returns                        
                        cv = CombinatorialPurgedCV(
                            n_folds=10,
                            n_test_folds=8
                        )
                        
                        # This generates MULTIPLE paths (real Monte Carlo)
                        mc_pred = cross_val_predict(
                            model_personal,
                            returns_df,
                            cv=cv
                        )
                        
                        # mc_pred is a Population of MultiPeriodPortfolio
                        # Get quantiles (real statistical confidence intervals)
                        portfolio_10th = mc_pred.quantile(measure=RatioMeasure.SHARPE_RATIO, q=0.10)
                        portfolio_50th = mc_pred.quantile(measure=RatioMeasure.SHARPE_RATIO, q=0.50)
                        portfolio_90th = mc_pred.quantile(measure=RatioMeasure.SHARPE_RATIO, q=0.90)
                        
                        # Display real confidence intervals
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.metric("10th Percentile (Worst)", f"{portfolio_10th.annualized_sharpe_ratio:.2f}")
                        with col2:
                            st.metric("50th Percentile (Median)", f"{portfolio_50th.annualized_sharpe_ratio:.2f}")
                        with col3:
                            st.metric("90th Percentile (Best)", f"{portfolio_90th.annualized_sharpe_ratio:.2f}")
                        
                        # Show distribution
                        st.write(mc_pred.summary())
            
            with tab4:
                st.write("**Complete timeline of your retirement journey:**")
                
                # Create detailed timeline table
                timeline_df = pd.DataFrame([{
                    'Year': d['Year'],
                    'Age': d['Age'],
                    'Annual Return (%)': f"{d['Annual Return']*100:.2f}",
                    'Annual Risk (%)': f"{d['Annual Volatility']*100:.2f}",
                    'Sharpe Ratio': f"{d['Sharpe Ratio']:.2f}",
                    'Projected Value': f"${d['Projected Value']:,.0f}",
                    'Risk Level': 'High' if d['Risk Tolerance'] > 7 else 'Low' if d['Risk Tolerance'] < 4 else 'Medium'
                } for d in glide_path_data])
                
                st.dataframe(
                    timeline_df.style.applymap(
                        lambda x: 'background-color: #90EE90' if x == 'Low' else 
                                  'background-color: #FFB6C1' if x == 'High' else 
                                  'background-color: #FFD700' if x == 'Medium' else '',
                        subset=['Risk Level']
                    ),
                    use_container_width=True
                )
                
                # Download timeline
                csv_timeline = timeline_df.to_csv(index=False)
                st.download_button(
                    label="📥 Download Timeline",
                    data=csv_timeline,
                    file_name="retirement_glide_path.csv",
                    mime="text/csv"
                )
                
                # Key milestones
                st.write("**Key Milestones:**")
                
                milestones = []
                for i, data in enumerate(glide_path_data):
                    if i == 0:
                        milestones.append(f"🏁 **Year {data['Year']} (Age {data['Age']}):** Start with ${data['Projected Value']:,.0f}")
                    elif data['Year'] == investment_period // 3:
                        milestones.append(f"🎯 **Year {data['Year']} (Age {data['Age']}):** Early career checkpoint - ${data['Projected Value']:,.0f}")
                    elif data['Year'] == investment_period * 2 // 3:
                        milestones.append(f"⚡ **Year {data['Year']} (Age {data['Age']}):** Mid-career peak accumulation - ${data['Projected Value']:,.0f}")
                    elif i == len(glide_path_data) - 1:
                        milestones.append(f"🎉 **Year {data['Year']} (Age {data['Age']}):** Retirement - ${data['Projected Value']:,.0f}")
                
                for milestone in milestones:
                    st.write(milestone)
        
        else:
            st.info("Enable automatic rebalancing to see how your portfolio should evolve over time.")
        
        # ============================================================================
        # SUMMARY & RECOMMENDATIONS
        # ============================================================================
        
        st.header("📋 Summary & Recommendations")
        
        # Create summary report
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("✅ Your Portfolio Summary")
            st.write(f"**Strategy:** {personal_portfolio.name}")
            st.write(f"**Risk Level:** {'Conservative' if risk_tolerance <= 3 else 'Aggressive' if risk_tolerance >= 8 else 'Balanced'}")
            st.write(f"**Investment Horizon:** {investment_period} years")
            st.write(f"**Initial Investment:** ${savings:,.0f}")
            
            if glide_path_enabled and len(glide_path_data) > 0:
                st.write(f"**Projected Final Value:** ${glide_path_data[-1]['Projected Value']:,.0f}")
                st.write(f"**Expected CAGR:** {path_df[path_df['Year'] > 0]['CAGR (%)'].mean():.2f}%")
        
        with col2:
            st.subheader("💡 Key Recommendations")
            
            recommendations = []
            
            # Risk-based recommendations
            if risk_tolerance <= 3:
                recommendations.append("🛡️ Your conservative approach prioritizes capital preservation - perfect for risk-averse investors")
            elif risk_tolerance >= 8:
                recommendations.append("🚀 Your aggressive strategy aims for maximum growth - ensure you can handle volatility")
            else:
                recommendations.append("⚖️ Your balanced approach offers good risk-adjusted returns")
            
            # Diversification
            significant_weights = sum(1 for w in personal_portfolio.weights if w > 0.05)
            if significant_weights < 3:
                recommendations.append("⚠️ Consider more diversification - currently concentrated in few assets")
            else:
                recommendations.append("✅ Good diversification across multiple assets")
            
            # Sharpe ratio
            if personal_portfolio.annualized_sharpe_ratio > 1.5:
                recommendations.append("⭐ Excellent risk-adjusted returns (Sharpe > 1.5)")
            elif personal_portfolio.annualized_sharpe_ratio < 0.5:
                recommendations.append("⚠️ Low risk-adjusted returns - consider adjusting allocation")
            
            # Investment horizon
            if investment_period < 10:
                recommendations.append("⏰ Short horizon - consider more conservative allocation")
            elif investment_period > 30:
                recommendations.append("⏳ Long horizon - you have time to ride out volatility")
            
            # Goal achievement
            if glide_path_enabled and len(glide_path_data) > 0:
                goal_gap = desired_amount - glide_path_data[-1]['Projected Value']
                if goal_gap > 0:
                    additional_monthly = (goal_gap / investment_period) / 12
                    recommendations.append(f"💰 To reach your goal, consider saving an additional ${additional_monthly:,.0f}/month")
            
            for rec in recommendations:
                st.write(rec)
        
        # ============================================================================
        # Action Items
        # ============================================================================
        
        st.subheader("📝 Next Steps")
        
        st.write("""
        1. **Review** your portfolio allocation and understand why each asset is included
        2. **Compare** different strategies (Min Vol, Max Sharpe, HRP) to see alternatives
        3. **Download** your allocation and timeline for reference
        4. **Rebalance** periodically (suggested: annually or after major market moves)
        5. **Monitor** performance and adjust as life circumstances change
        """)
        
        # Export complete report
        with st.expander("📄 Export Complete Report"):
            
            report_data = {
                'Portfolio Summary': {
                    'Name': personal_portfolio.name,
                    'Annual Return': f"{personal_portfolio.annualized_mean*100:.2f}%",
                    'Annual Volatility': f"{personal_portfolio.annualized_standard_deviation*100:.2f}%",
                    'Sharpe Ratio': f"{personal_portfolio.annualized_sharpe_ratio:.2f}",
                    'Max Drawdown': f"{personal_portfolio.max_drawdown*100:.2f}%"
                },
                'Allocations': personal_weights_df.to_dict('records')
            }
            
            if glide_path_enabled and len(glide_path_data) > 0:
                report_data['Glide Path'] = timeline_df.to_dict('records')
            
            import json
            report_json = json.dumps(report_data, indent=2)
            
            st.download_button(
                label="📥 Download Complete Report (JSON)",
                data=report_json,
                file_name="retirement_portfolio_report.json",
                mime="application/json"
            )
        
        # ============================================================================
        # Disclaimer
        # ============================================================================
        
        st.warning("""
        **⚠️ Important Disclaimer:**
        
        This tool is for educational and informational purposes only. It is not financial advice.
        
        - Past performance does not guarantee future results
        - All investments carry risk, including potential loss of principal
        - Projections are based on historical data and may not reflect actual future performance
        - Consult with a qualified financial advisor before making investment decisions
        - Consider your personal circumstances, tax situation, and risk tolerance
        
        **Data Source:** Yahoo Finance | **Optimization:** skfolio library
        """)
        
        # Hide Streamlit style
        hide_streamlit_style = """
        <style>
        #MainMenu {visibility: hidden;}
        footer {visibility: hidden;}
        </style>
        """
        st.markdown(hide_streamlit_style, unsafe_allow_html=True)
        
        # Footer
        st.markdown("---")
        st.markdown("""
        <div style='text-align: center'>
            <p><strong>Retirement Portfolio Optimizer</strong></p>
            <p>Powered by skfolio & Streamlit</p>
        </div>
        """, unsafe_allow_html=True)
