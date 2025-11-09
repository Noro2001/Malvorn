"""
Backtest report generation.

Creates HTML reports with equity curves, distributions, and metrics.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.utils.logger import get_logger

logger = get_logger(__name__)

# Try plotly, fallback to matplotlib
try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    try:
        import matplotlib
        matplotlib.use("Agg")  # Non-interactive backend
        import matplotlib.pyplot as plt
        MATPLOTLIB_AVAILABLE = True
    except ImportError:
        MATPLOTLIB_AVAILABLE = False


class BacktestReporter:
    """Generates HTML reports from backtest results."""
    
    def __init__(self, config: dict[str, Any]):
        """
        Initialize reporter.
        
        Args:
            config: Backtest configuration
        """
        self.config = config
        self.backtest_config = config.get("backtest", {})
        self.report_dir = Path(self.backtest_config.get("report_dir", "backtest_reports"))
        self.report_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Backtest reporter initialized: report_dir={self.report_dir}")
    
    def generate_html_report(
        self,
        results: dict[str, Any],
        symbol: str,
        from_date: datetime,
        to_date: datetime,
    ) -> Path:
        """
        Generate comprehensive HTML report.
        
        Args:
            results: Backtest results dictionary
            symbol: Trading symbol
            from_date: Start date
            to_date: End date
            
        Returns:
            Path to generated HTML file
        """
        logger.info(f"Generating HTML report for {symbol}")
        
        # Create report filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_file = self.report_dir / f"backtest_{symbol}_{timestamp}.html"
        
        # Build HTML content
        html_parts = []
        
        # Header
        html_parts.append(self._html_header(symbol, from_date, to_date))
        
        # Summary metrics
        html_parts.append(self._html_summary(results))
        
        # Equity curve
        html_parts.append(self._html_equity_curve(results))
        
        # Drawdown chart
        html_parts.append(self._html_drawdown(results))
        
        # Trade distributions
        html_parts.append(self._html_distributions(results))
        
        # Per-regime performance (if available)
        if "regime_breakdown" in results:
            html_parts.append(self._html_regime_breakdown(results))
        
        # Indicator contribution (if available)
        if "indicator_contribution" in results:
            html_parts.append(self._html_indicator_contribution(results))
        
        # Footer
        html_parts.append(self._html_footer())
        
        # Write HTML file
        html_content = "\n".join(html_parts)
        with open(report_file, "w", encoding="utf-8") as f:
            f.write(html_content)
        
        logger.info(f"HTML report saved to: {report_file}")
        
        return report_file
    
    def _html_header(self, symbol: str, from_date: datetime, to_date: datetime) -> str:
        """Generate HTML header."""
        return f"""
<!DOCTYPE html>
<html>
<head>
    <title>Backtest Report - {symbol}</title>
    <meta charset="utf-8">
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; background: #f5f5f5; }}
        .container {{ max-width: 1200px; margin: 0 auto; background: white; padding: 20px; border-radius: 8px; }}
        h1 {{ color: #333; border-bottom: 2px solid #4CAF50; padding-bottom: 10px; }}
        h2 {{ color: #555; margin-top: 30px; }}
        .metrics {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin: 20px 0; }}
        .metric {{ background: #f9f9f9; padding: 15px; border-radius: 5px; border-left: 4px solid #4CAF50; }}
        .metric-label {{ font-size: 12px; color: #666; text-transform: uppercase; }}
        .metric-value {{ font-size: 24px; font-weight: bold; color: #333; margin-top: 5px; }}
        .chart {{ margin: 20px 0; }}
        table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
        th, td {{ padding: 10px; text-align: left; border-bottom: 1px solid #ddd; }}
        th {{ background: #4CAF50; color: white; }}
        tr:hover {{ background: #f5f5f5; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>Backtest Report: {symbol}</h1>
        <p><strong>Period:</strong> {from_date.date()} to {to_date.date()}</p>
        <p><strong>Generated:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
"""
    
    def _html_summary(self, results: dict[str, Any]) -> str:
        """Generate summary metrics section."""
        metrics_html = []
        
        metrics = [
            ("Total Trades", results.get("total_trades", 0)),
            ("Win Rate", f"{results.get('win_rate', 0) * 100:.2f}%"),
            ("Profit Factor", f"{results.get('profit_factor', 0):.2f}"),
            ("Expectancy", f"${results.get('expectancy', 0):.2f}"),
            ("Total P&L", f"${results.get('total_pnl', 0):.2f}"),
            ("Final Balance", f"${results.get('final_balance', 0):.2f}"),
            ("Return", f"{results.get('return_pct', 0):.2f}%"),
            ("Max Drawdown", f"{results.get('max_drawdown', 0) * 100:.2f}%"),
            ("Sharpe Ratio", f"{results.get('sharpe_ratio', 0):.2f}"),
            ("Sortino Ratio", f"{results.get('sortino_ratio', 0):.2f}"),
        ]
        
        for label, value in metrics:
            metrics_html.append(f"""
            <div class="metric">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
            </div>
            """)
        
        return f"""
        <h2>Summary Metrics</h2>
        <div class="metrics">
            {''.join(metrics_html)}
        </div>
        """
    
    def _html_equity_curve(self, results: dict[str, Any]) -> str:
        """Generate equity curve chart."""
        equity_curve = results.get("equity_curve", [])
        
        if not equity_curve:
            return "<h2>Equity Curve</h2><p>No equity data available.</p>"
        
        # Create simple HTML table chart (fallback)
        # In production, use plotly or matplotlib to generate image
        equity_df = pd.DataFrame({"Equity": equity_curve})
        equity_df["Drawdown"] = (equity_df["Equity"] - equity_df["Equity"].cummax()) / equity_df["Equity"].cummax() * 100
        
        table_rows = []
        for i, (idx, row) in enumerate(equity_df.iterrows()):
            if i % max(1, len(equity_df) // 50) == 0:  # Sample for display
                table_rows.append(f"<tr><td>{i}</td><td>${row['Equity']:.2f}</td><td>{row['Drawdown']:.2f}%</td></tr>")
        
        return f"""
        <h2>Equity Curve</h2>
        <div class="chart">
            <p><strong>Initial Balance:</strong> ${results.get('initial_balance', 0):.2f}</p>
            <p><strong>Final Balance:</strong> ${results.get('final_balance', 0):.2f}</p>
            <table>
                <tr><th>Bar</th><th>Equity</th><th>Drawdown %</th></tr>
                {''.join(table_rows[:50])}
            </table>
            <p><em>Note: Chart shows sampled data. Full data available in JSON export.</em></p>
        </div>
        """
    
    def _html_drawdown(self, results: dict[str, Any]) -> str:
        """Generate drawdown chart."""
        equity_curve = results.get("equity_curve", [])
        
        if not equity_curve:
            return ""
        
        equity_series = pd.Series(equity_curve)
        running_max = equity_series.cummax()
        drawdown = (equity_series - running_max) / running_max * 100
        
        max_dd = abs(drawdown.min())
        max_dd_idx = drawdown.idxmin()
        
        return f"""
        <h2>Drawdown Analysis</h2>
        <div class="chart">
            <p><strong>Maximum Drawdown:</strong> {max_dd:.2f}%</p>
            <p><strong>Max DD Occurred at:</strong> Bar {max_dd_idx}</p>
        </div>
        """
    
    def _html_distributions(self, results: dict[str, Any]) -> str:
        """Generate trade distribution charts."""
        trades = results.get("trades", [])
        
        if not trades:
            return ""
        
        trades_df = pd.DataFrame(trades)
        
        # Time of day distribution
        if "entry_time" in trades_df.columns:
            trades_df["entry_time"] = pd.to_datetime(trades_df["entry_time"])
            trades_df["hour"] = trades_df["entry_time"].dt.hour
            hour_dist = trades_df["hour"].value_counts().sort_index()
            
            hour_table = "<table><tr><th>Hour</th><th>Trades</th></tr>"
            for hour, count in hour_dist.items():
                hour_table += f"<tr><td>{hour:02d}:00</td><td>{count}</td></tr>"
            hour_table += "</table>"
        else:
            hour_table = "<p>Time data not available.</p>"
        
        # Day of week distribution
        if "entry_time" in trades_df.columns:
            trades_df["day_of_week"] = trades_df["entry_time"].dt.day_name()
            day_dist = trades_df["day_of_week"].value_counts()
            
            day_table = "<table><tr><th>Day</th><th>Trades</th></tr>"
            for day, count in day_dist.items():
                day_table += f"<tr><td>{day}</td><td>{count}</td></tr>"
            day_table += "</table>"
        else:
            day_table = "<p>Time data not available.</p>"
        
        return f"""
        <h2>Trade Distributions</h2>
        <div class="chart">
            <h3>Time of Day</h3>
            {hour_table}
            <h3>Day of Week</h3>
            {day_table}
        </div>
        """
    
    def _html_regime_breakdown(self, results: dict[str, Any]) -> str:
        """Generate per-regime performance breakdown."""
        regime_breakdown = results.get("regime_breakdown", {})
        
        if not regime_breakdown:
            return ""
        
        table_rows = []
        for regime, metrics in regime_breakdown.items():
            table_rows.append(f"""
            <tr>
                <td>{regime}</td>
                <td>{metrics.get('trades', 0)}</td>
                <td>{metrics.get('win_rate', 0) * 100:.2f}%</td>
                <td>${metrics.get('total_pnl', 0):.2f}</td>
                <td>{metrics.get('sharpe', 0):.2f}</td>
            </tr>
            """)
        
        return f"""
        <h2>Per-Regime Performance</h2>
        <table>
            <tr>
                <th>Regime</th>
                <th>Trades</th>
                <th>Win Rate</th>
                <th>Total P&L</th>
                <th>Sharpe</th>
            </tr>
            {''.join(table_rows)}
        </table>
        """
    
    def _html_indicator_contribution(self, results: dict[str, Any]) -> str:
        """Generate indicator contribution analysis."""
        contribution = results.get("indicator_contribution", {})
        
        if not contribution:
            return ""
        
        table_rows = []
        for indicator, metrics in contribution.items():
            table_rows.append(f"""
            <tr>
                <td>{indicator}</td>
                <td>{metrics.get('supporting_trades', 0)}</td>
                <td>{metrics.get('avg_pnl', 0):.2f}</td>
                <td>{metrics.get('contribution_pct', 0):.2f}%</td>
            </tr>
            """)
        
        return f"""
        <h2>Indicator Contribution</h2>
        <table>
            <tr>
                <th>Indicator</th>
                <th>Supporting Trades</th>
                <th>Avg P&L</th>
                <th>Contribution %</th>
            </tr>
            {''.join(table_rows)}
        </table>
        """
    
    def _html_footer(self) -> str:
        """Generate HTML footer."""
        return """
    </div>
</body>
</html>
"""
