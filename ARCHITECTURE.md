# Multi-Modal Agentic AI Architecture

This document visualizes the complete end-to-end architecture of the **Multi-Agent Medical CT Scan Analysis System**. It demonstrates how the native GUI, the CrewAI Swarm, and the fine-tuned computer vision model all interact to produce the final medical report.

## System Architecture Diagram

```mermaid
graph TD
    %% Styling
    classDef user interface fill:#282a36,stroke:#64ffda,stroke-width:2px,color:#f8f8f2
    classDef orchestrator fill:#44475a,stroke:#ff79c6,stroke-width:2px,color:#f8f8f2
    classDef agent fill:#6272a4,stroke:#8be9fd,stroke-width:2px,color:#f8f8f2
    classDef vision fill:#ffb86c,stroke:#ff5555,stroke-width:2px,color:#282a36
    classDef tool fill:#f1fa8c,stroke:#f8f8f2,stroke-width:2px,color:#282a36
    
    subgraph "1. User Interface (PyQt6)"
        UI[Drag & Drop GUI Window]:::user
        Worker[Background QThread]:::user
    end

    subgraph "2. CrewAI Orchestration (main.py)"
        Crew[CrewAI Process: Sequential]:::orchestrator
        Gemini[(Google Gemini Flash Lite LLM)]:::orchestrator
    end

    subgraph "3. The AI Agent Swarm (medical_agents.py)"
        Agent1[🕵️ Diagnostic Radiologist]:::agent
        Agent2[🧑‍⚕️ Medical Diagnostician]:::agent
        Agent3[📝 Medical Report Specialist]:::agent
    end

    subgraph "4. Multi-Modal Vision Layer (scan_analyzer.py)"
        Tool[🛠️ Tool: Medical Scan Analyzer]:::tool
        Swin[🧠 Swin-Tiny Transformer Model]:::vision
        Data[(PyTorch Checkpoint)]:::vision
    end

    %% Workflow Connections
    UI -- "Drops CT Scan Image" --> Worker
    Worker -- "Calls run_medical_analysis()" --> Crew
    
    Crew -- "Orchestrates" --> Agent1
    Crew -- "Powers Reasoning" --> Gemini
    Agent1 -. "Uses LLM Context" .-> Gemini
    Agent2 -. "Uses LLM Context" .-> Gemini
    Agent3 -. "Uses LLM Context" .-> Gemini

    %% Agent 1 Flow
    Agent1 -- "Executes Tool on Image" --> Tool
    Tool -- "Loads Weights" --> Data
    Tool -- "Runs Inference" --> Swin
    Swin -- "Returns Probabilities (e.g. 87% Adenocarcinoma)" --> Tool
    Tool -- "Passes Raw Data" --> Agent1
    
    %% Handoffs
    Agent1 -- "Passes Vision Findings" --> Agent2
    Agent2 -- "Passes Clinical Diagnosis" --> Agent3
    
    %% Final Output
    Agent3 -- "Generates Final Markdown Report" --> Crew
    Crew -- "Returns Data" --> Worker
    Worker -- "Streams to UI" --> UI

```

## How the AI Works (Step-by-Step)

### 1. The Trigger
When you drop an image into the PyQt6 window, the UI spins up a background thread (to prevent freezing). This thread hands the image path over to the **CrewAI Orchestrator**.

### 2. Agent 1: The Vision Agent
The Orchestrator wakes up the **Diagnostic Radiologist**. Because an LLM (Gemini) cannot "see" a CT scan perfectly on its own, we equipped this agent with a custom **Tool** (`scan_analyzer.py`).
- The agent decides to use the tool, feeding it the image path.
- The tool silently boots up your PyTorch environment, loads the fine-tuned **Swin-Tiny Transformer** (trained on the Kaggle dataset), and analyzes the pixels.
- The tool returns the hard probabilities (e.g., `87.4% Adenocarcinoma`) back to the agent in text format.

### 3. Agent 2: The Clinical Agent
The Orchestrator takes the Radiologist's findings and passes them to the **Medical Diagnostician**. 
- This agent acts as the reasoning engine. It looks at the high probability of Adenocarcinoma and uses the Gemini LLM's vast medical knowledge to formulate a differential diagnosis, determine what the findings mean clinically, and figure out the next steps (like a biopsy).

### 4. Agent 3: The Reporting Agent
The Orchestrator passes everything to the **Medical Report Specialist**.
- This agent is instructed strictly on formatting. It takes the clinical reasoning and structures it into a beautiful, professional Markdown document with tables, bold text, and clinical disclaimers.

### 5. The Output
The final document is passed all the way back up the chain to the UI's background thread, which renders the HTML in your window!
