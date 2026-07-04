"""
Main Orchestrator — Multi-Agent Medical CT Scan Analysis System

Kicks off the CrewAI swarm to analyze a chest CT scan through
three sequential agents: Vision → Clinical → Reporting.
"""
import sys
import os
from pathlib import Path
from datetime import datetime

# Ensure project root is on the path
sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv
load_dotenv()

from crewai import Crew, Process
from agents.medical_agents import create_agents, create_tasks
from config import PATIENT_DATA_DIR, OUTPUT_DIR, MODEL_CHECKPOINT


def find_sample_scan():
    """Find a sample CT scan image to analyze."""
    # Look in patient_data directory first
    for ext in ["*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif"]:
        scans = list(PATIENT_DATA_DIR.glob(ext))
        if scans:
            return scans[0]

    # Fallback: look in test data
    from config import DATA_DIR
    test_dir = DATA_DIR / "test"
    if not test_dir.exists():
        test_dir = DATA_DIR / "Test"
    if test_dir.exists():
        for class_dir in test_dir.iterdir():
            if class_dir.is_dir():
                for ext in ["*.jpg", "*.jpeg", "*.png"]:
                    images = list(class_dir.glob(ext))
                    if images:
                        return images[0]

    return None


def run_medical_analysis(scan_path_str: str) -> str:
    """Run the multi-agent medical analysis swarm on a specific image."""
    scan_path = Path(scan_path_str)
    
    if not MODEL_CHECKPOINT.exists():
        raise FileNotFoundError(f"Trained model not found at: {MODEL_CHECKPOINT}. Run `python train_swin.py` first.")

    if not scan_path.exists():
        raise FileNotFoundError(f"Scan image not found at: {scan_path}")

    # Create agents and tasks
    vision_agent, clinical_agent, reporting_agent = create_agents()
    tasks = create_tasks(
        vision_agent, clinical_agent, reporting_agent,
        str(scan_path.resolve()),
    )

    # Create the crew
    medical_swarm = Crew(
        agents=[vision_agent, clinical_agent, reporting_agent],
        tasks=tasks,
        process=Process.sequential,
        verbose=True,
    )

    # Execute the swarm
    final_report = medical_swarm.kickoff()

    # Save the report
    report_content = str(final_report)

    # Add metadata header
    full_report = (
        f"---\n"
        f"title: AI-Assisted Medical CT Scan Analysis Report\n"
        f"date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"scan: {scan_path.name}\n"
        f"model: Swin-Tiny (Fine-tuned)\n"
        f"system: Multi-Agent CrewAI Swarm\n"
        f"---\n\n"
        f"{report_content}\n"
    )

    report_path = OUTPUT_DIR / f"medical_report_{scan_path.stem}.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(full_report)
        
    return full_report


def main():
    """CLI entry point for running the multi-agent medical analysis swarm."""
    print("=" * 70)
    print("  🏥 Multi-Agent Medical CT Scan Analysis System")
    print("  ════════════════════════════════════════════════")
    print(f"  Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 70)

    # Find a scan to analyze
    scan_path = find_sample_scan()
    if scan_path is None:
        print("\n❌ No CT scan images found!")
        print(f"   Place scan images in: {PATIENT_DATA_DIR}")
        sys.exit(1)

    print(f"\n📋 Scan to analyze: {scan_path}")
    print(f"   File size: {scan_path.stat().st_size / 1024:.1f} KB")
    
    print("\n🚀 Starting multi-agent analysis pipeline...")
    print("   Agent 1: 🔍 Vision Agent (Swin Transformer Analysis)")
    print("   Agent 2: 🏥 Clinical Agent (Diagnostic Reasoning)")
    print("   Agent 3: 📝 Reporting Agent (Report Generation)")
    print("-" * 70)

    try:
        report = run_medical_analysis(str(scan_path))
        
        print("\n" + "=" * 70)
        print("  📄 FINAL MEDICAL REPORT")
        print("=" * 70)
        print(report)
        print("=" * 70)
        print(f"\n💾 Report saved successfully to output directory.")
        print("✅ Multi-agent analysis complete!")
    except Exception as e:
        print(f"\n❌ Error during analysis: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
