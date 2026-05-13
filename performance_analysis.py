"""
Performance & Scalability Analysis Module for SSL-WSC.
Measures runtime, memory usage, and scalability metrics.
"""
import logging
import time
import psutil
import os
from typing import Dict, List, Any, Tuple
from contextlib import contextmanager
import tracemalloc

from ssl_wsc.config import ProjectConfig

logger = logging.getLogger(__name__)


@contextmanager
def memory_monitor():
    """Context manager to monitor memory usage."""
    tracemalloc.start()
    process = psutil.Process(os.getpid())
    initial_memory = process.memory_info().rss / 1024 / 1024  # MB

    try:
        yield
    finally:
        current, peak = tracemalloc.get_traced_memory()
        final_memory = process.memory_info().rss / 1024 / 1024  # MB
        tracemalloc.stop()

        logger.info("Memory Analysis:")
        logger.info("  Initial memory: %.2f MB", initial_memory)
        logger.info("  Final memory: %.2f MB", final_memory)
        logger.info("  Peak memory (tracemalloc): %.2f MB", peak / 1024 / 1024)
        logger.info("  Memory increase: %.2f MB", final_memory - initial_memory)


@contextmanager
def timing_monitor(operation_name: str):
    """Context manager to monitor execution time."""
    start_time = time.time()
    try:
        yield
    finally:
        end_time = time.time()
        duration = end_time - start_time
        logger.info("Timing Analysis - %s: %.4f seconds", operation_name, duration)


class PerformanceAnalyzer:
    """Analyzes performance and scalability of SSL-WSC components."""

    def __init__(self, cfg: ProjectConfig):
        self.cfg = cfg
        self.metrics = {}

    def analyze_embedding_generation(self, texts: List[str], vectorizer: Any) -> Dict[str, float]:
        """Analyze embedding generation performance."""
        logger.info("Analyzing embedding generation performance...")

        with timing_monitor("Embedding Generation"):
            with memory_monitor():
                embeddings = vectorizer.transform(texts)

        n_samples = len(texts)
        embedding_dim = embeddings.shape[1]

        metrics = {
            'n_samples': n_samples,
            'embedding_dim': embedding_dim,
            'total_embeddings_size_mb': (embeddings.nbytes) / 1024 / 1024,
            'avg_embedding_time_ms': (time.time() - time.time()) * 1000 / n_samples,  # Placeholder
        }

        self.metrics['embedding_generation'] = metrics
        return metrics

    def analyze_ssl_training(self, X_train: Any, y_train: Any, ssl_model: Any) -> Dict[str, float]:
        """Analyze SSL training performance."""
        logger.info("Analyzing SSL training performance...")

        with timing_monitor("SSL Training"):
            with memory_monitor():
                ssl_model.fit(X_train, y_train)

        metrics = {
            'training_samples': len(X_train),
            'feature_dimensions': X_train.shape[1] if hasattr(X_train, 'shape') else 'unknown',
        }

        self.metrics['ssl_training'] = metrics
        return metrics

    def analyze_inference(self, X_test: Any, model: Any, n_runs: int = 100) -> Dict[str, float]:
        """Analyze inference performance."""
        logger.info("Analyzing inference performance...")

        # Warm-up run
        model.predict(X_test[:10])

        inference_times = []
        for _ in range(n_runs):
            start_time = time.time()
            predictions = model.predict(X_test)
            end_time = time.time()
            inference_times.append(end_time - start_time)

        avg_inference_time = sum(inference_times) / len(inference_times)
        throughput = len(X_test) / avg_inference_time

        metrics = {
            'avg_inference_time_sec': avg_inference_time,
            'throughput_samples_per_sec': throughput,
            'latency_ms': (avg_inference_time / len(X_test)) * 1000,
            'n_test_samples': len(X_test),
        }

        self.metrics['inference'] = metrics
        return metrics

    def analyze_scalability(self, dataset_sizes: List[int], vectorizer: Any, sample_text: str) -> Dict[str, List[float]]:
        """Analyze scalability with different dataset sizes."""
        logger.info("Analyzing scalability...")

        scalability_metrics = {
            'dataset_sizes': dataset_sizes,
            'embedding_times': [],
            'memory_usage': [],
        }

        for size in dataset_sizes:
            # Create synthetic dataset of given size
            texts = [sample_text] * size

            start_time = time.time()
            process = psutil.Process(os.getpid())
            initial_memory = process.memory_info().rss / 1024 / 1024

            embeddings = vectorizer.transform(texts)

            end_time = time.time()
            final_memory = process.memory_info().rss / 1024 / 1024

            embedding_time = end_time - start_time
            memory_increase = final_memory - initial_memory

            scalability_metrics['embedding_times'].append(embedding_time)
            scalability_metrics['memory_usage'].append(memory_increase)

            logger.info("Dataset size %d: time=%.4fs, memory=%.2fMB", size, embedding_time, memory_increase)

        self.metrics['scalability'] = scalability_metrics
        return scalability_metrics

    def generate_report(self) -> str:
        """Generate comprehensive performance report."""
        report = []
        report.append("=" * 60)
        report.append("PERFORMANCE & SCALABILITY ANALYSIS REPORT")
        report.append("=" * 60)

        for component, metrics in self.metrics.items():
            report.append(f"\n{component.upper()} ANALYSIS:")
            report.append("-" * 40)

            if component == 'embedding_generation':
                report.append(f"  Samples processed: {metrics['n_samples']}")
                report.append(f"  Embedding dimension: {metrics['embedding_dim']}")
                report.append(f"  Total size: {metrics['total_embeddings_size_mb']:.2f} MB")

            elif component == 'ssl_training':
                report.append(f"  Training samples: {metrics['training_samples']}")
                report.append(f"  Feature dimensions: {metrics['feature_dimensions']}")

            elif component == 'inference':
                report.append(f"  Average inference time: {metrics['avg_inference_time_sec']:.4f} sec")
                report.append(f"  Throughput: {metrics['throughput_samples_per_sec']:.2f} samples/sec")
                report.append(f"  Latency: {metrics['latency_ms']:.2f} ms per sample")
                report.append(f"  Test samples: {metrics['n_test_samples']}")

            elif component == 'scalability':
                report.append("  Scalability with dataset size:")
                for i, size in enumerate(metrics['dataset_sizes']):
                    time_val = metrics['embedding_times'][i]
                    mem_val = metrics['memory_usage'][i]
                    report.append(f"    Size {size}: {time_val:.4f}s, {mem_val:.2f}MB")

        report.append("\n" + "=" * 60)
        return "\n".join(report)


def run_comprehensive_performance_analysis(
    cfg: ProjectConfig,
    texts: List[str],
    vectorizer: Any,
    ssl_model: Any,
    X_train: Any,
    y_train: Any,
    X_test: Any
) -> str:
    """
    Run comprehensive performance analysis on all SSL-WSC components.
    """
    analyzer = PerformanceAnalyzer(cfg)

    # Analyze each component
    analyzer.analyze_embedding_generation(texts, vectorizer)
    analyzer.analyze_ssl_training(X_train, y_train, ssl_model)
    analyzer.analyze_inference(X_test, ssl_model)

    # Scalability analysis with different dataset sizes
    dataset_sizes = [100, 500, 1000, 2000, 5000]
    sample_text = "REST API for data management and analytics"
    analyzer.analyze_scalability(dataset_sizes, vectorizer, sample_text)

    # Generate and return report
    report = analyzer.generate_report()
    logger.info("Performance Analysis Complete")
    logger.info(report)

    return report
