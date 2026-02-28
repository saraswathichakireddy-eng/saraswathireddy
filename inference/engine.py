import time
import logging
import threading
from concurrent.futures import ThreadPoolExecutor

logger = logging.getLogger(__name__)

class InferenceEngine:
    def __init__(self, max_workers: int = 8):
        self.executor = ThreadPoolExecutor(max_workers=max_workers)
        self.predictor = None  # loaded separately

    def load_predictor(self, predictor_path: str = "ml.predictor_mock"):
        """Import and instantiate FinAccessPredictor (or mock during dev)"""
        logger.info(f"Loading predictor from {predictor_path}")
        import importlib
        try:
            # We are using ml/predictor_mock.py
            module = importlib.import_module(predictor_path)
            # The mock class is named PredictorMock based on earlier setup
            self.predictor = module.PredictorMock()
            logger.info("Predictor loaded successfully.")
        except Exception as e:
            logger.error(f"Failed to load predictor: {e}")
            raise

    def process_prediction(self, applicant_data: dict) -> dict:
        """Internal method executed by thread pool for a single prediction"""
        start_time = time.time()
        thread_name = threading.current_thread().name
        logger.info(f"[Thread: {thread_name}] Starting prediction for applicant data...")
        
        # Call the predictor logic
        result = {}
        if self.predictor:
            # Our mock expects predict(data)
            result = self.predictor.predict(applicant_data)
        else:
            logger.warning("Predictor not loaded! Returning empty logic.")
            
        end_time = time.time()
        processing_time_ms = (end_time - start_time) * 1000
        logger.info(f"[Thread: {thread_name}] Finished prediction in {processing_time_ms:.2f} ms")
        
        result["processing_time_ms"] = processing_time_ms
        return result

    def predict_single(self, applicant_data: dict) -> dict:
        """Submit predict() to thread pool for a single item"""
        future = self.executor.submit(self.process_prediction, applicant_data)
        return future.result()

    def predict_batch(self, applicants: list[dict]) -> list[dict]:
        """Submit ALL predictions to thread pool simultaneously using executor.map"""
        start_time = time.time()
        
        # Use executor.map to process batch items in parallel
        # list() forces the map generator to evaluate.
        results = list(self.executor.map(self.process_prediction, applicants))
        
        end_time = time.time()
        total_batch_time_ms = (end_time - start_time) * 1000
        
        # Add total_batch_time_ms to each result
        for result in results:
            result["total_batch_time_ms"] = total_batch_time_ms
            
        return results

    def benchmark_single_vs_multi(self, test_batch: list[dict]) -> dict:
        """Benchmark sequential execution vs thread pool execution"""
        if not self.predictor:
            logger.warning("Predictor not loaded before benchmark. Automatically loading.")
            self.load_predictor()
            
        logger.info(f"Starting benchmark with {len(test_batch)} items...")
        
        # 1. Run test_batch sequentially (workers=1 basically, meaning synchronous loop)
        sequential_start = time.time()
        sequential_results = []
        for item in test_batch:
             sequential_results.append(self.process_prediction(item))
        sequential_end = time.time()
        sequential_ms = (sequential_end - sequential_start) * 1000

        # 2. Run test_batch with self.executor (workers=8) 
        parallel_start = time.time()
        parallel_results = list(self.executor.map(self.process_prediction, test_batch))
        parallel_end = time.time()
        parallel_ms = (parallel_end - parallel_start) * 1000
        
        speedup_ratio = sequential_ms / parallel_ms if parallel_ms > 0 else 0

        logger.info(f"Benchmark Complete. Sequential: {sequential_ms:.2f}ms, Parallel: {parallel_ms:.2f}ms, Speedup: {speedup_ratio:.2f}x")
        
        return {
            "sequential_ms": sequential_ms,
            "parallel_ms": parallel_ms,
            "speedup_ratio": speedup_ratio
        }

    def shutdown(self):
        """Shutdown the executor thread pool"""
        logger.info("Shutting down Inference Engine executor...")
        self.executor.shutdown(wait=True)

# Global engine instance
engine = InferenceEngine(max_workers=8)

def startup_engine():
    logger.info("Starting up global Inference Engine...")
    engine.load_predictor("ml.predictor_mock")

def shutdown_engine():
    engine.shutdown()
