"""
Chart generator utility for creating candlestick charts for computer vision
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle
from pathlib import Path
import os
from typing import List, Dict, Optional
from loguru import logger

try:
    import mplfinance as mpf
    MPLFINANCE_AVAILABLE = True
    logger.info("mplfinance available for professional candlestick charts")
except ImportError:
    MPLFINANCE_AVAILABLE = False
    logger.warning("mplfinance not available - using matplotlib for basic charts")


class CandlestickChartGenerator:
    """Generate candlestick charts for computer vision input"""
    
    def __init__(self, chart_size: tuple = (224, 224), chart_days: int = 30):
        """
        Initialize chart generator
        
        Args:
            chart_size: Output image size (width, height)
            chart_days: Number of days to include in each chart
        """
        self.chart_size = chart_size
        self.chart_days = chart_days
        self.output_dir = Path("data/vision")
        
        # Configure matplotlib for clean charts
        plt.style.use('dark_background')
        
    def create_candlestick_chart(self, 
                               df: pd.DataFrame, 
                               title: str = "",
                               save_path: Optional[str] = None,
                               show_volume: bool = True) -> str:
        """
        Create a single candlestick chart
        
        Args:
            df: DataFrame with OHLCV data
            title: Chart title
            save_path: Path to save chart image
            show_volume: Whether to include volume subplot
            
        Returns:
            Path to saved chart image
        """
        if len(df) < 5:
            logger.warning(f"Insufficient data for chart: {len(df)} days")
            return None
            
        try:
            if MPLFINANCE_AVAILABLE:
                return self._create_mplfinance_chart(df, title, save_path, show_volume)
            else:
                return self._create_matplotlib_chart(df, title, save_path, show_volume)
                
        except Exception as e:
            logger.error(f"Failed to create chart: {e}")
            return None
    
    def _create_mplfinance_chart(self, 
                               df: pd.DataFrame, 
                               title: str,
                               save_path: str,
                               show_volume: bool) -> str:
        """Create chart using mplfinance library"""
        
        # Prepare data for mplfinance
        df_chart = df.copy()
        df_chart.index = pd.to_datetime(df_chart.index)
        
        # Configure style
        style = mpf.make_mpf_style(
            base_mpl_style='dark_background',
            marketcolors=mpf.make_marketcolors(
                up='#26a69a', down='#ef5350',
                edge='inherit',
                wick={'up': '#26a69a', 'down': '#ef5350'},
                volume='in'
            ),
            gridstyle='-',
            gridcolor='#3d3d3d'
        )
        
        # Configure plot parameters
        plot_config = {
            'type': 'candle',
            'style': style,
            'figsize': (self.chart_size[0]/100, self.chart_size[1]/100),
            'title': title,
            'volume': show_volume,
            'savefig': save_path,
            'tight_layout': True,
            'scale_padding': {'left': 0.3, 'top': 0.8, 'right': 0.5, 'bottom': 0.5}
        }
        
        # Create the plot
        mpf.plot(df_chart[['Open', 'High', 'Low', 'Close', 'Volume']], **plot_config)
        
        logger.debug(f"Created mplfinance chart: {save_path}")
        return save_path
    
    def _create_matplotlib_chart(self, 
                               df: pd.DataFrame, 
                               title: str,
                               save_path: str,
                               show_volume: bool) -> str:
        """Create chart using pure matplotlib"""
        
        # Create figure and axes
        if show_volume:
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(self.chart_size[0]/100, self.chart_size[1]/100),
                                         gridspec_kw={'height_ratios': [3, 1]}, facecolor='black')
        else:
            fig, ax1 = plt.subplots(1, 1, figsize=(self.chart_size[0]/100, self.chart_size[1]/100),
                                  facecolor='black')
        
        # Convert dates for plotting
        dates = pd.to_datetime(df.index)
        x_coords = np.arange(len(dates))
        
        # Plot candlesticks
        for i, (idx, row) in enumerate(df.iterrows()):
            open_price = row['Open']
            high_price = row['High']
            low_price = row['Low']
            close_price = row['Close']
            
            # Determine color
            color = '#26a69a' if close_price >= open_price else '#ef5350'
            
            # Draw wick (high-low line)
            ax1.plot([i, i], [low_price, high_price], color=color, linewidth=1)
            
            # Draw body (open-close rectangle)
            body_height = abs(close_price - open_price)
            body_bottom = min(open_price, close_price)
            
            rect = Rectangle((i-0.3, body_bottom), 0.6, body_height, 
                           facecolor=color, edgecolor=color, alpha=0.8)
            ax1.add_patch(rect)
        
        # Style the price chart
        ax1.set_xlim(-0.5, len(df)-0.5)
        ax1.set_title(title, color='white', fontsize=10)
        ax1.tick_params(colors='white', labelsize=8)
        ax1.grid(True, alpha=0.3, color='#3d3d3d')
        ax1.set_facecolor('black')
        
        # Format x-axis with dates
        if len(dates) > 10:
            # Show fewer dates for readability
            tick_indices = np.linspace(0, len(dates)-1, 5).astype(int)
            ax1.set_xticks(tick_indices)
            ax1.set_xticklabels([dates[i].strftime('%m/%d') for i in tick_indices])
        else:
            ax1.set_xticks(x_coords)
            ax1.set_xticklabels([d.strftime('%m/%d') for d in dates])
        
        # Plot volume if requested
        if show_volume and 'Volume' in df.columns:
            colors = ['#26a69a' if close >= open else '#ef5350' 
                     for close, open in zip(df['Close'], df['Open'])]
            ax2.bar(x_coords, df['Volume'], color=colors, alpha=0.7)
            ax2.set_xlim(-0.5, len(df)-0.5)
            ax2.set_title('Volume', color='white', fontsize=8)
            ax2.tick_params(colors='white', labelsize=6)
            ax2.grid(True, alpha=0.3, color='#3d3d3d')
            ax2.set_facecolor('black')
            ax2.set_xticks([])  # Hide x-axis labels on volume chart
        
        # Save the chart
        plt.tight_layout()
        plt.savefig(save_path, facecolor='black', dpi=100, bbox_inches='tight')
        plt.close()
        
        logger.debug(f"Created matplotlib chart: {save_path}")
        return save_path
    
    def generate_charts_for_dataset(self, 
                                  df: pd.DataFrame, 
                                  ticker: str,
                                  output_subdir: Optional[str] = None) -> List[str]:
        """
        Generate candlestick charts for an entire dataset
        
        Args:
            df: DataFrame with OHLCV data
            ticker: Stock ticker symbol
            output_subdir: Subdirectory within vision folder
            
        Returns:
            List of paths to generated chart images
        """
        logger.info(f"Generating candlestick charts for {ticker}")
        
        # Setup output directory
        if output_subdir:
            chart_dir = self.output_dir / output_subdir / ticker
        else:
            chart_dir = self.output_dir / ticker
        chart_dir.mkdir(parents=True, exist_ok=True)
        
        generated_paths = []
        
        # Ensure the dataframe has a proper datetime index
        if 'Date' in df.columns:
            df_sorted = df.set_index('Date')
            df_sorted.index = pd.to_datetime(df_sorted.index)
        else:
            df_sorted = df.sort_index()
            if not pd.api.types.is_datetime64_any_dtype(df_sorted.index):
                df_sorted.index = pd.to_datetime(df_sorted.index)
        
        # Generate chart for each day (using sliding window)
        for i in range(self.chart_days, len(df_sorted)):
            # Get window of data ending at current day
            end_idx = i
            start_idx = max(0, end_idx - self.chart_days)
            window_data = df_sorted.iloc[start_idx:end_idx+1]
            
            # Get the date for filename
            current_date = df_sorted.index[end_idx]
            if not pd.api.types.is_datetime64_any_dtype(type(current_date)):
                current_date = pd.to_datetime(current_date)
            date_str = current_date.strftime('%Y-%m-%d')
            
            # Create chart filename
            chart_filename = f"{date_str}.png"
            chart_path = chart_dir / chart_filename
            
            # Generate chart
            title = f"{ticker} - {date_str}"
            result_path = self.create_candlestick_chart(
                df=window_data,
                title=title,
                save_path=str(chart_path),
                show_volume=True
            )
            
            if result_path:
                generated_paths.append(str(chart_path))
        
        logger.info(f"Generated {len(generated_paths)} charts for {ticker}")
        return generated_paths


# Legacy class compatibility
class ChartGenerator(CandlestickChartGenerator):
    """Legacy compatibility - use CandlestickChartGenerator instead"""
    
    def generate_chart(self, ohlc_data, save_path=None):
        """Generate candlestick chart - legacy method"""
        return self.create_candlestick_chart(ohlc_data, save_path=save_path)
    
    def save_chart(self, chart, filepath):
        """Save chart to file - legacy method"""
        pass
