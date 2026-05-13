"""
Advanced Visualizations for SSL-WSC (Phase 8).
Implements UMAP/TSNE plots, category heatmaps, prediction timelines, and multi-model comparisons.
"""
import logging
from typing import List, Dict, Any, Tuple, Optional, Union
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
import umap
from pathlib import Path
import warnings

from ssl_wsc.config import ProjectConfig

logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')


class SSLVisualizer:
    """Advanced visualization toolkit for SSL-WSC analysis."""

    def __init__(self, cfg: ProjectConfig):
        self.cfg = cfg
        self.plots_dir = Path(cfg.ARTIFACTS_DIR) / "visualizations"
        self.plots_dir.mkdir(exist_ok=True)

        # Set style for matplotlib
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")

        logger.info("SSL Visualizer initialized")

    def create_api_similarity_plot(self, embeddings: np.ndarray,
                                 labels: np.ndarray,
                                 api_metadata: List[Dict[str, Any]],
                                 method: str = 'umap',
                                 title: str = "API Similarity Visualization") -> go.Figure:
        """
        Create UMAP/TSNE plot showing API similarity in embedding space.

        Args:
            embeddings: API embeddings (N, D)
            labels: API category labels (N,)
            api_metadata: API metadata for hover information
            method: 'umap' or 'tsne'
            title: Plot title

        Returns:
            Plotly figure
        """
        logger.info(f"Creating {method.upper()} similarity plot...")

        # Reduce dimensionality
        if method.lower() == 'umap':
            reducer = umap.UMAP(n_components=2, random_state=self.cfg.RANDOM_STATE,
                              n_neighbors=15, min_dist=0.1)
        else:  # tsne
            reducer = TSNE(n_components=2, random_state=self.cfg.RANDOM_STATE,
                          perplexity=min(30, len(embeddings)-1))

        # Standardize embeddings
        scaler = StandardScaler()
        embeddings_scaled = scaler.fit_transform(embeddings)

        # Reduce to 2D
        coords_2d = reducer.fit_transform(embeddings_scaled)

        # Create dataframe for plotting
        df = pd.DataFrame({
            'x': coords_2d[:, 0],
            'y': coords_2d[:, 1],
            'category': labels,
            'api_title': [api.get('title', f'API {i}') for i, api in enumerate(api_metadata)],
            'api_description': [api.get('description', '')[:100] + '...' if len(api.get('description', '')) > 100 else api.get('description', '')
                              for api in api_metadata]
        })

        # Create interactive scatter plot
        fig = px.scatter(
            df, x='x', y='y', color='category',
            hover_data=['api_title', 'api_description'],
            title=f"{title} ({method.upper()})",
            labels={'category': 'API Category', 'x': f'{method.upper()} 1', 'y': f'{method.upper()} 2'}
        )

        fig.update_traces(marker=dict(size=8, opacity=0.7))
        fig.update_layout(
            height=600,
            showlegend=True,
            legend_title="Categories"
        )

        # Save plot
        plot_path = self.plots_dir / f"api_similarity_{method}.html"
        fig.write_html(str(plot_path))
        logger.info(f"Saved interactive plot to {plot_path}")

        return fig

    def create_category_distribution_heatmap(self, predictions_dict: Dict[str, np.ndarray],
                                           true_labels: np.ndarray,
                                           model_names: List[str]) -> go.Figure:
        """
        Create heatmap showing category distribution across different models.

        Args:
            predictions_dict: Dictionary of model predictions {model_name: predictions}
            true_labels: True labels
            model_names: List of model names

        Returns:
            Plotly figure with subplots
        """
        logger.info("Creating category distribution heatmap...")

        n_models = len(model_names)
        n_cols = min(3, n_models)
        n_rows = (n_models + n_cols - 1) // n_cols

        fig = make_subplots(
            rows=n_rows, cols=n_cols,
            subplot_titles=model_names,
            specs=[[{'type': 'heatmap'} for _ in range(n_cols)] for _ in range(n_rows)]
        )

        for i, model_name in enumerate(model_names):
            if model_name not in predictions_dict:
                continue

            predictions = predictions_dict[model_name]

            # Create confusion matrix
            cm = confusion_matrix(true_labels, predictions, normalize='true')

            row = i // n_cols + 1
            col = i % n_cols + 1

            # Add heatmap
            fig.add_trace(
                go.Heatmap(
                    z=cm,
                    x=[f'Pred {i}' for i in range(cm.shape[1])],
                    y=[f'True {i}' for i in range(cm.shape[0])],
                    colorscale='Blues',
                    showscale=i == 0,  # Only show scale for first plot
                    hoverongaps=False
                ),
                row=row, col=col
            )

        fig.update_layout(
            title="Category Distribution Heatmaps Across Models",
            height=300 * n_rows,
            showlegend=False
        )

        # Save plot
        plot_path = self.plots_dir / "category_distribution_heatmaps.html"
        fig.write_html(str(plot_path))
        logger.info(f"Saved heatmap to {plot_path}")

        return fig

    def create_prediction_timeline(self, performance_history: List[Dict[str, Any]],
                                 title: str = "Model Performance Timeline") -> go.Figure:
        """
        Create timeline showing model performance evolution during training/active learning.

        Args:
            performance_history: List of performance metrics over time
            title: Plot title

        Returns:
            Plotly figure
        """
        logger.info("Creating prediction timeline...")

        if not performance_history:
            # Create empty plot
            fig = go.Figure()
            fig.add_annotation(text="No performance history available",
                             xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
            return fig

        # Extract metrics
        steps = list(range(1, len(performance_history) + 1))
        accuracies = [p.get('accuracy', 0) for p in performance_history]
        macro_f1 = [p.get('macro_f1', 0) for p in performance_history]
        labeled_samples = [p.get('labeled_samples', 0) for p in performance_history]

        # Create subplot figure
        fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=("Performance Metrics", "Labeled Samples Over Time"),
            specs=[[{"secondary_y": True}], [{"secondary_y": False}]]
        )

        # Performance metrics
        fig.add_trace(
            go.Scatter(x=steps, y=accuracies, mode='lines+markers', name='Accuracy',
                      line=dict(color='blue', width=3)),
            row=1, col=1, secondary_y=False
        )

        fig.add_trace(
            go.Scatter(x=steps, y=macro_f1, mode='lines+markers', name='Macro F1',
                      line=dict(color='red', width=3)),
            row=1, col=1, secondary_y=False
        )

        # Labeled samples
        fig.add_trace(
            go.Scatter(x=steps, y=labeled_samples, mode='lines+markers', name='Labeled Samples',
                      line=dict(color='green', width=3)),
            row=2, col=1
        )

        fig.update_layout(
            title=title,
            height=600,
            showlegend=True
        )

        fig.update_xaxes(title_text="Training Step", row=1, col=1)
        fig.update_xaxes(title_text="Training Step", row=2, col=1)
        fig.update_yaxes(title_text="Score", row=1, col=1, secondary_y=False)
        fig.update_yaxes(title_text="Count", row=2, col=1)

        # Save plot
        plot_path = self.plots_dir / "prediction_timeline.html"
        fig.write_html(str(plot_path))
        logger.info(f"Saved timeline to {plot_path}")

        return fig

    def create_multi_model_comparison(self, model_results: Dict[str, Dict[str, float]],
                                    metrics: List[str] = ['accuracy', 'macro_f1', 'weighted_f1'],
                                    title: str = "Multi-Model Performance Comparison") -> go.Figure:
        """
        Create radar chart comparing multiple models across different metrics.

        Args:
            model_results: Dictionary of {model_name: {metric_name: value}}
            metrics: List of metrics to compare
            title: Plot title

        Returns:
            Plotly figure
        """
        logger.info("Creating multi-model comparison...")

        model_names = list(model_results.keys())

        # Create radar chart
        fig = go.Figure()

        for model_name in model_names:
            values = []
            for metric in metrics:
                value = model_results[model_name].get(metric, 0)
                values.append(value)

            # Close the radar chart
            values.append(values[0])

            fig.add_trace(go.Scatterpolar(
                r=values,
                theta=metrics + [metrics[0]],
                fill='toself',
                name=model_name
            ))

        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 1]
                )),
            title=title,
            showlegend=True,
            height=600
        )

        # Save plot
        plot_path = self.plots_dir / "multi_model_comparison.html"
        fig.write_html(str(plot_path))
        logger.info(f"Saved comparison to {plot_path}")

        return fig

    def create_feature_importance_plot(self, feature_importance: Dict[str, float],
                                      title: str = "Feature Importance Analysis") -> go.Figure:
        """
        Create horizontal bar chart showing feature importance.

        Args:
            feature_importance: Dictionary of {feature_name: importance_score}
            title: Plot title

        Returns:
            Plotly figure
        """
        logger.info("Creating feature importance plot...")

        # Sort features by importance
        sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
        features, scores = zip(*sorted_features[:20])  # Top 20 features

        fig = go.Figure()

        fig.add_trace(go.Bar(
            x=scores,
            y=features,
            orientation='h',
            marker_color='lightblue',
            showlegend=False
        ))

        fig.update_layout(
            title=title,
            xaxis_title="Importance Score",
            yaxis_title="Features",
            height=max(400, len(features) * 20),
            margin=dict(l=200)  # More space for long feature names
        )

        # Save plot
        plot_path = self.plots_dir / "feature_importance.html"
        fig.write_html(str(plot_path))
        logger.info(f"Saved feature importance to {plot_path}")

        return fig

    def create_ssl_progress_dashboard(self, experiment_results: Dict[str, Any]) -> Dict[str, go.Figure]:
        """
        Create comprehensive SSL progress dashboard with multiple visualizations.

        Args:
            experiment_results: Results from experimental framework

        Returns:
            Dictionary of plotly figures
        """
        logger.info("Creating SSL progress dashboard...")

        dashboard_plots = {}

        # 1. Labeled fraction vs accuracy plot
        if 'labeled_fraction_experiments' in experiment_results:
            fractions = experiment_results['labeled_fraction_experiments']['labeled_fractions']
            methods = experiment_results['labeled_fraction_experiments']['methods']

            fig = go.Figure()

            for method in methods:
                accuracies = []
                for fraction in fractions:
                    # Average across runs
                    acc_sum = 0
                    count = 0
                    for run in experiment_results['labeled_fraction_experiments']['runs']:
                        try:
                            acc = run['fractions'][fraction]['methods'][method]['accuracy']
                            acc_sum += acc
                            count += 1
                        except KeyError:
                            continue
                    accuracies.append(acc_sum / count if count > 0 else 0)

                fig.add_trace(go.Scatter(
                    x=fractions, y=accuracies, mode='lines+markers',
                    name=method, line=dict(width=3)
                ))

            fig.update_layout(
                title="SSL Performance vs Labeled Data Fraction",
                xaxis_title="Labeled Fraction",
                yaxis_title="Accuracy",
                height=500
            )

            dashboard_plots['labeled_fraction_progress'] = fig

        # 2. Ablation study results
        if 'ablation_study' in experiment_results:
            configs = list(experiment_results['ablation_study']['results'].keys())
            accuracies = []

            for config in configs:
                try:
                    acc = experiment_results['ablation_study']['results'][config]['accuracy']
                    accuracies.append(acc)
                except KeyError:
                    accuracies.append(0)

            fig = go.Figure()

            fig.add_trace(go.Bar(
                x=configs, y=accuracies,
                marker_color='lightgreen',
                showlegend=False
            ))

            fig.update_layout(
                title="Ablation Study: Feature Contribution",
                xaxis_title="Feature Configuration",
                yaxis_title="Accuracy",
                height=500
            )

            fig.update_xaxes(tickangle=45)

            dashboard_plots['ablation_study'] = fig

        # Save all dashboard plots
        for plot_name, fig in dashboard_plots.items():
            plot_path = self.plots_dir / f"{plot_name}.html"
            fig.write_html(str(plot_path))
            logger.info(f"Saved dashboard plot {plot_name} to {plot_path}")

        return dashboard_plots

    def create_model_drift_monitor(self, predictions_over_time: List[np.ndarray],
                                 timestamps: List[str],
                                 title: str = "Model Drift Monitoring") -> go.Figure:
        """
        Create visualization for monitoring model drift over time.

        Args:
            predictions_over_time: List of prediction arrays at different time points
            timestamps: Corresponding timestamps
            title: Plot title

        Returns:
            Plotly figure
        """
        logger.info("Creating model drift monitor...")

        if not predictions_over_time:
            fig = go.Figure()
            fig.add_annotation(text="No drift data available",
                             xref="paper", yref="paper", x=0.5, y=0.5, showarrow=False)
            return fig

        # Calculate prediction distribution changes
        distributions = []
        for preds in predictions_over_time:
            unique, counts = np.unique(preds, return_counts=True)
            dist = dict(zip(unique, counts / len(preds)))
            distributions.append(dist)

        # Create heatmap of prediction distributions over time
        all_categories = set()
        for dist in distributions:
            all_categories.update(dist.keys())
        all_categories = sorted(all_categories)

        # Create matrix
        dist_matrix = []
        for dist in distributions:
            row = [dist.get(cat, 0) for cat in all_categories]
            dist_matrix.append(row)

        fig = go.Figure()

        fig.add_trace(go.Heatmap(
            z=dist_matrix,
            x=[f'Cat {cat}' for cat in all_categories],
            y=timestamps,
            colorscale='Viridis',
            hoverongaps=False
        ))

        fig.update_layout(
            title=title,
            xaxis_title="API Categories",
            yaxis_title="Time",
            height=400
        )

        # Save plot
        plot_path = self.plots_dir / "model_drift_monitor.html"
        fig.write_html(str(plot_path))
        logger.info(f"Saved drift monitor to {plot_path}")

        return fig

    def export_visualization_report(self, plots_dict: Dict[str, go.Figure],
                                  report_path: str = "visualization_report.html") -> str:
        """
        Export all visualizations to a single HTML report.

        Args:
            plots_dict: Dictionary of plotly figures
            report_path: Path for the report

        Returns:
            Path to the generated report
        """
        logger.info("Exporting visualization report...")

        # Create HTML content
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>SSL-WSC Advanced Visualizations Report</title>
            <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 20px; }}
                .plot-container {{ margin: 20px 0; border: 1px solid #ddd; padding: 10px; }}
                h1, h2 {{ color: #333; }}
                .summary {{ background-color: #f9f9f9; padding: 15px; border-radius: 5px; margin: 20px 0; }}
            </style>
        </head>
        <body>
            <h1>SSL-WSC Advanced Visualizations Report</h1>
            <div class="summary">
                <h2>Report Summary</h2>
                <p>This report contains {len(plots_dict)} advanced visualizations for the SSL-WSC project.</p>
                <ul>
                    <li>API similarity visualizations (UMAP/TSNE)</li>
                    <li>Category distribution analysis</li>
                    <li>Model performance timelines</li>
                    <li>Multi-model comparisons</li>
                    <li>Feature importance analysis</li>
                    <li>SSL experimental results</li>
                </ul>
            </div>
        """

        for plot_name, fig in plots_dict.items():
            # Convert plot to HTML
            plot_html = fig.to_html(full_html=False, include_plotlyjs=False)

            html_content += f"""
            <div class="plot-container">
                <h2>{plot_name.replace('_', ' ').title()}</h2>
                {plot_html}
            </div>
            """

        html_content += """
        </body>
        </html>
        """

        # Save report
        report_file = self.plots_dir / report_path
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(html_content)

        logger.info(f"Exported visualization report to {report_file}")
        return str(report_file)


def create_demo_visualizations(cfg: ProjectConfig) -> Dict[str, Any]:
    """
    Create demo visualizations for the SSL-WSC system.

    Args:
        cfg: Project configuration

    Returns:
        Dictionary with visualization results
    """
    logger.info("Creating demo visualizations...")

    visualizer = SSLVisualizer(cfg)

    # This would create actual visualizations in practice
    # For now, return status indicating visualizations are ready
    return {
        'status': 'visualization_system_ready',
        'available_plots': [
            'api_similarity_umap',
            'api_similarity_tsne',
            'category_distribution_heatmap',
            'prediction_timeline',
            'multi_model_comparison',
            'feature_importance',
            'ssl_progress_dashboard',
            'model_drift_monitor'
        ],
        'description': 'Advanced visualization system implemented. '
                      'Call individual methods to generate specific plots.'
    }
