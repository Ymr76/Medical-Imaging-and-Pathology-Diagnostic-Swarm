"""
CrewAI Agent & Task Definitions for the Medical Analysis Swarm.

Defines three specialized agents:
  1. Vision Agent   — runs the Swin Transformer tool on CT scans
  2. Clinical Agent — interprets findings with medical reasoning
  3. Reporting Agent — generates a structured medical report
"""
import os
from crewai import Agent, Task, LLM
from tools.scan_analyzer import analyze_medical_scan
from config import GEMINI_API_KEY


def get_llm():
    """Configure the LLM backend for CrewAI agents."""
    return LLM(
        model="gemini/gemini-flash-lite-latest",
        api_key=GEMINI_API_KEY,
    )


def create_agents():
    """Create the three specialized medical agents."""
    llm = get_llm()

    vision_agent = Agent(
        role="Diagnostic Radiologist",
        goal=(
            "Accurately analyze medical chest CT scan imagery to identify "
            "potential tissue pathologies including adenocarcinoma, large cell "
            "carcinoma, squamous cell carcinoma, or confirm normal findings."
        ),
        backstory=(
            "You are an expert AI radiologist trained on millions of clinical "
            "chest CT images. You use a state-of-the-art Swin Transformer deep "
            "learning model to detect and classify lung pathologies with high "
            "precision. You always report the raw model output faithfully."
        ),
        verbose=True,
        allow_delegation=False,
        tools=[analyze_medical_scan],
        llm=llm,
    )

    clinical_agent = Agent(
        role="Medical Diagnostician",
        goal=(
            "Interpret raw visual findings from CT scan analysis and synthesize "
            "them into a clinically meaningful diagnostic assessment, considering "
            "differential diagnoses and recommended follow-up procedures."
        ),
        backstory=(
            "You are a senior pulmonologist and oncologist with 20 years of "
            "clinical experience. You understand how to correlate imaging data "
            "with real-world medical literature. You provide nuanced clinical "
            "interpretations that account for confidence levels and potential "
            "differential diagnoses."
        ),
        verbose=True,
        allow_delegation=False,
        llm=llm,
    )

    reporting_agent = Agent(
        role="Medical Report Specialist",
        goal=(
            "Structure all clinical findings, diagnostic interpretations, and "
            "recommended next steps into a professional, comprehensive medical "
            "report suitable for physician review."
        ),
        backstory=(
            "You are an expert in medical documentation and administration. "
            "You ensure all relevant data, confidence metrics, and clinical "
            "recommendations are presented clearly and professionally in "
            "standard medical report format."
        ),
        verbose=True,
        allow_delegation=False,
        llm=llm,
    )

    return vision_agent, clinical_agent, reporting_agent


def create_tasks(vision_agent, clinical_agent, reporting_agent, scan_path: str):
    """Create the sequential task chain for the medical analysis pipeline."""

    analysis_task = Task(
        description=(
            f'Analyze the patient chest CT scan located at: "{scan_path}". '
            f"Use the Medical Scan Analyzer tool to process this image. "
            f"Report the complete raw classification output including all "
            f"class probabilities and any clinical flags."
        ),
        expected_output=(
            "A complete raw classification report from the Swin Transformer "
            "model, including the primary detection, confidence percentage, "
            "and breakdown of probabilities for all four classes "
            "(adenocarcinoma, large cell carcinoma, squamous cell carcinoma, normal)."
        ),
        agent=vision_agent,
    )

    diagnosis_task = Task(
        description=(
            "Based on the imaging analysis results from the previous task, "
            "provide a thorough clinical interpretation. Consider: "
            "1) What the primary finding means clinically, "
            "2) The significance of the confidence level, "
            "3) Potential differential diagnoses, "
            "4) Any relevant clinical context about the detected pathology, "
            "5) Recommended follow-up procedures or additional tests."
        ),
        expected_output=(
            "A detailed clinical interpretation including: diagnostic assessment, "
            "clinical significance of findings, differential diagnosis considerations, "
            "and specific recommendations for follow-up procedures."
        ),
        agent=clinical_agent,
        context=[analysis_task],
    )

    reporting_task = Task(
        description=(
            "Create a comprehensive, professional medical report in markdown "
            "format that synthesizes all findings. The report must include: "
            "1) Patient scan metadata, "
            "2) AI model analysis results with confidence scores, "
            "3) Clinical interpretation and diagnostic assessment, "
            "4) Differential diagnosis considerations, "
            "5) Recommended next steps and follow-up, "
            "6) A disclaimer that this is AI-assisted analysis requiring "
            "physician verification."
        ),
        expected_output=(
            "A complete, professionally formatted medical report in markdown "
            "with all sections: header, findings, interpretation, diagnosis, "
            "recommendations, and disclaimer. The report should be ready "
            "for physician review."
        ),
        agent=reporting_agent,
        context=[diagnosis_task],
    )

    return [analysis_task, diagnosis_task, reporting_task]
