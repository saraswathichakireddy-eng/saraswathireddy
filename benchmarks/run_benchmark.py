import json
import logging
import random
from inference.engine import engine

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def generate_mock_data(num_samples: int = 50) -> list[dict]:
    data = []
    for _ in range(num_samples):
        data.append({
            "age": random.randint(18, 70),
            "income": random.randint(20000, 200000),
            "loan_amount": random.randint(5000, 1000000),
            "loan_term": random.choice([12, 24, 36, 48, 60, 120, 240, 360]),
            "credit_score": random.randint(300, 850),
            "employment_years": random.randint(0, 40),
            "existing_loans": random.randint(0, 5),
            "monthly_expenses": random.randint(500, 10000),
            "property_value": random.randint(50000, 2000000),
            "education_level": random.randint(12, 20)
        })
    return data

def run_benchmark():
    # Load predictor into engine
    engine.load_predictor("ml.predictor_mock")
    
    # Generate 50 items test batch
    test_batch = generate_mock_data(50)
    
    # Run the benchmark
    results = engine.benchmark_single_vs_multi(test_batch)
    
    # Save the output
    output_file = "benchmarks/benchmark_report.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=4)
        
    logger.info(f"Benchmark report saved to {output_file}")
    
    # Clean shutdown
    engine.shutdown()

if __name__ == "__main__":
    run_benchmark()
