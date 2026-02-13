🧠 Large Language Models as a Psychologist for FND Patients

A Privacy-Preserving On-Device Therapeutic AI System

📌 Overview

This project explores the design and deployment of a local-first therapeutic conversational AI system built to support individuals with Functional Neurological Disorder (FND).

The system leverages quantised Large Language Models (LLMs) combined with a Retrieval-Augmented Generation (RAG) pipeline to deliver structured, CBT-aligned therapeutic dialogue while maintaining strict privacy standards.

Unlike cloud-based mental health chatbots, this solution is designed to run fully on-device, ensuring GDPR-aligned privacy, low latency, and secure handling of sensitive mental health data.

🎯 Problem Statement

Many therapeutic chatbots:

Rely on cloud APIs

Transmit sensitive patient data externally

Lack explainability and domain grounding

Are not optimised for niche neurological conditions like FND

This project aims to:

Design a privacy-preserving therapeutic assistant

Ensure responses are grounded in structured CBT knowledge

Demonstrate feasibility of deploying quantised LLMs locally

Maintain ethical and regulatory alignment in healthcare AI

🏗 System Architecture
1️⃣ Quantised LLM

Base model: LLaMA-based architecture

4-bit quantisation (GGUF/GPTQ)

Optimised for local inference

Reduced memory footprint for edge-device deployment

2️⃣ Retrieval-Augmented Generation (RAG)

Curated CBT knowledge base (1000+ entries)

Semantic search over structured therapeutic content

Context injection before generation

Reduces hallucination risk

3️⃣ Dialogue Layer

Prompt engineering for therapeutic tone

Structured conversation memory

Emotion-aware response scaffolding

4️⃣ Privacy Layer

Fully local processing

No cloud API calls

GDPR-aligned data handling

No persistent storage of identifiable data

🔬 Methodology

Preprocessed CBT-based therapeutic materials

Created vector embeddings for semantic retrieval

Built a RAG pipeline integrating:

Query embedding

Top-k document retrieval

Context injection into prompt

Implemented 4-bit quantised inference pipeline

Iteratively evaluated:

Response coherence

Clinical relevance

Hallucination frequency

Context retention

📊 Key Features

✔ On-device LLM inference
✔ RAG-based grounding for clinical alignment
✔ Privacy-preserving architecture
✔ Prompt engineering for supportive dialogue
✔ Scalable modular design

🛠 Technologies Used

Python

PyTorch

LLaMA (Quantised)

GGUF / GPTQ

FAISS / Vector Retrieval

Pandas

spaCy

Flask (for interface prototype)

📈 Impact & Outcomes

Demonstrated feasibility of local therapeutic LLM deployment

Reduced hallucinated responses through RAG grounding

Maintained clinically relevant conversational structure

Ensured privacy-first design suitable for sensitive healthcare use

This project highlights the potential of combining LLM optimisation, retrieval systems, and healthcare ethics to create scalable, safe conversational AI tools.

⚠ Ethical Considerations

This system is designed as a support tool, not a replacement for licensed medical professionals.

Key safeguards:

No diagnostic claims

Clear user disclaimers

No medical prescription suggestions

Emphasis on coping strategies and support pathways

🚀 Future Improvements

Integration of structured emotion classification

User-feedback adaptive fine-tuning

Clinical validation study

Deployment testing on embedded hardware

Reinforcement Learning from Human Feedback (RLHF)

📚 Research Context

This project was developed as part of postgraduate research exploring:

“Large Language Models as a Psychologist for FND Patients”

It focuses on the intersection of:

NLP

Mental health AI

Privacy-preserving ML

Ethical healthcare systems

📬 Contact

Gokul Senthilkumar
📍 UK
🔗 LinkedIn: https://www.linkedin.com/in/gokul-s-a093aa24a/

💻 GitHub: https://github.com/gokul200902
