import os
import glob
import json
import logging
import pandas as pd

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def parse_locust_csv(file_path):
    """Parse Locust stats CSV and return relevant metrics."""
    try:
        # Locust generates *_stats.csv with an "Aggregated" row at the end
        df = pd.read_csv(file_path)
        
        # We want the "Aggregated" row
        agg_row = df[df['Name'] == 'Aggregated'].iloc[0]
        
        return {
            "RPS": float(agg_row.get("Requests/s", 0)),
            "Avg_ms": float(agg_row.get("Average Response Time", 0)),
            "P95_ms": float(agg_row.get("95%", 0)),
            "P99_ms": float(agg_row.get("99%", 0)),
            "Failure_rate": float(agg_row.get("Failure %", 0)) if pd.notna(agg_row.get("Failure %")) else (float(agg_row.get("Failures/s", 0)) / float(agg_row.get("Requests/s", 1))) * 100 if "Failures/s" in df.columns else 0.0
        }
    except Exception as e:
        logger.error(f"Error parsing {file_path}: {e}")
        return None

def analyze_benchmarks(benchmarks_dir: str = "benchmarks"):
    report_data = {
        "locust": {},
        "engine": {},
        "verdicts": {}
    }
    
    # 1. Read Locust CSVs for 10, 50, 100 users
    # We expect files like locust_10_stats.csv, locust_50_stats.csv, etc.
    csv_files = glob.glob(os.path.join(benchmarks_dir, "*_stats.csv"))
    
    for file in csv_files:
        # Extract user count from filename (e.g., locust_50_stats.csv -> 50)
        filename = os.path.basename(file)
        try:
            parts = filename.split('_')
            # Look for the number in the filename
            user_count = next((part for part in parts if part.isdigit()), "Unknown")
            
            stats = parse_locust_csv(file)
            if stats:
                report_data["locust"][f"{user_count}_users"] = stats
        except Exception as e:
            logger.warning(f"Could not parse user count from {filename}: {e}")
            
    # If no CSVs found, add placeholder data for demonstration/tests
    if not report_data["locust"]:
        logger.warning("No Locust CSV files found. Run Locust tests first.")
    
    # 2. Read Engine benchmark report
    engine_report_path = os.path.join(benchmarks_dir, "benchmark_report.json")
    if os.path.exists(engine_report_path):
        try:
            with open(engine_report_path, 'r') as f:
                report_data["engine"] = json.load(f)
        except Exception as e:
            logger.error(f"Error reading engine report: {e}")
    else:
        logger.warning(f"Engine report not found at {engine_report_path}")
        
    # 3. Calculate Verdicts (for 50 users specifically, or the best available)
    # (PASS if: RPS>20 at 50users, Avg<500ms, P95<1200ms, failure<1%)
    target_stats = report_data["locust"].get("50_users", {})
    if not target_stats and report_data["locust"]:
        # Fallback to the first available if 50 isn't there
        first_key = list(report_data["locust"].keys())[0]
        target_stats = report_data["locust"][first_key]
        logger.info(f"Using {first_key} stats for verdicts since 50_users is missing")
        
    if target_stats:
        report_data["verdicts"] = {
            "RPS>20": target_stats.get("RPS", 0) > 20,
            "Avg<500ms": target_stats.get("Avg_ms", float('inf')) < 500,
            "P95<1200ms": target_stats.get("P95_ms", float('inf')) < 1200,
            "failure<1%": target_stats.get("Failure_rate", float('inf')) < 1.0
        }
        
        all_passed = all(report_data["verdicts"].values())
        report_data["overall_pass"] = all_passed
    else:
        report_data["overall_pass"] = False

    return report_data

def generate_markdown_report(report_data, output_path="benchmarks/BENCHMARK_REPORT.md"):
    markdown = "# FinAccess API Benchmark Report\n\n"
    
    # 1. Summary Table
    markdown += "## Performance Under Load (Locust)\n\n"
    if report_data["locust"]:
        markdown += "| Users | RPS | Avg ms | P95 ms | P99 ms | Failure % |\n"
        markdown += "|-------|-----|--------|--------|--------|---------|\n"
        
        # Sort keys numerically if possible
        def get_sort_key(k):
            try:
                return int(k.split('_')[0])
            except:
                return 0
                
        sorted_keys = sorted(report_data["locust"].keys(), key=get_sort_key)
        
        for k in sorted_keys:
            stats = report_data["locust"][k]
            users = k.split('_')[0]
            markdown += f"| {users} | {stats.get('RPS', 0):.2f} | {stats.get('Avg_ms', 0):.2f} | "
            markdown += f"{stats.get('P95_ms', 0):.2f} | {stats.get('P99_ms', 0):.2f} | {stats.get('Failure_rate', 0):.2f}% |\n"
    else:
        markdown += "*No Locust data available. Run Locust tests to populate this table.*\n"
        
    markdown += "\n"
    
    # 2. Engine Single vs Multi Table
    markdown += "## Inference Engine Concurrency (50 Batch)\n\n"
    if report_data["engine"]:
        engine = report_data["engine"]
        markdown += "| Workers | Total Time (ms) | Speedup |\n"
        markdown += "|---------|----------------|---------|\n"
        markdown += f"| 1 (Sequential) | {engine.get('sequential_ms', 0):.2f} | 1.0x |\n"
        markdown += f"| 8 (Parallel) | {engine.get('parallel_ms', 0):.2f} | {engine.get('speedup_ratio', 0):.2f}x |\n"
    else:
        markdown += "*No Engine data available. Run `run_benchmark.py` first.*\n"
        
    markdown += "\n"
    
    # 3. Verdicts
    markdown += "## Concurrency Requirements Verdict\n\n"
    if report_data["verdicts"]:
        v = report_data["verdicts"]
        markdown += f"- RPS > 20 at 50 users: **{'PASS' if v.get('RPS>20') else 'FAIL'}**\n"
        markdown += f"- Avg Response < 500ms: **{'PASS' if v.get('Avg<500ms') else 'FAIL'}**\n"
        markdown += f"- P95 Response < 1200ms: **{'PASS' if v.get('P95<1200ms') else 'FAIL'}**\n"
        markdown += f"- Failure Rate < 1%: **{'PASS' if v.get('failure<1%') else 'FAIL'}**\n\n"
        
        verdict_str = "YES" if report_data.get("overall_pass") else "NO"
        markdown += f"### System meets concurrency requirements: {verdict_str}\n"
    else:
        markdown += "*Missing data to determine verdicts.*\n"
        
    # Write to file
    with open(output_path, 'w') as f:
        f.write(markdown)
        
    return markdown

def main():
    logger.info("Generating benchmark report...")
    data = analyze_benchmarks()
    
    # Save JSON
    json_path = "benchmarks/BENCHMARK_REPORT.json"
    with open(json_path, 'w') as f:
        json.dump(data, f, indent=4)
    logger.info(f"JSON data saved to {json_path}")
        
    # Save and print Markdown
    markdown = generate_markdown_report(data)
    
    print("\n" + "="*50 + "\n")
    print(markdown)
    print("="*50 + "\n")
    logger.info("Markdown report saved to benchmarks/BENCHMARK_REPORT.md")

if __name__ == "__main__":
    main()
