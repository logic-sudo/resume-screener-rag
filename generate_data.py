import argparse
import json
from pathlib import Path

RESUMES_DIR = Path("data/resumes")
EVAL_FILE = Path("data/eval_dataset.json")

SAMPLE_RESUMES = {
    "cand_01_arjun_mehta.txt": """ARJUN MEHTA
Senior Data Engineer | Bengaluru, India

SUMMARY
Data Engineer with 5+ years of experience architecting cloud-native ETL pipelines, Medallion architectures, and real-time streaming systems on AWS and Databricks.

TECHNICAL SKILLS
Languages: Python, SQL, Scala, Bash
Big Data & Cloud: PySpark, Apache Spark, Databricks, Delta Lake, Snowflake, AWS (S3, Glue, EMR, Redshift), Apache Airflow
Databases: PostgreSQL, MongoDB, Redis

WORK EXPERIENCE
Lead Data Engineer | FinScale Technologies (2023 - Present)
- Architected a multi-hop Medallion architecture (Bronze, Silver, Gold) using Databricks and Delta Lake, reducing daily batch processing latency by 42%.
- Built automated data quality validation frameworks in PySpark processing 1.2TB of daily financial transactions.
- Migrated legacy on-prem warehouse workloads to Snowflake using Snowpark Python.

Data Engineer | CloudPulse Analytics (2021 - 2023)
- Designed orchestration workflows in Apache Airflow ingesting data from REST APIs and Kafka streams into AWS S3 and Redshift.
- Optimized complex SQL analytical queries, cutting warehouse compute costs by 28%.

EDUCATION
B.Tech in Computer Science and Engineering | Pune Institute of Computer Technology (2017 - 2021)
""",
    "cand_02_priya_nair.txt": """PRIYA NAIR
Machine Learning & NLP Engineer

Experience
AI Research Engineer — VerveAI Labs (2022 – Present)
* Developed production Retrieval-Augmented Generation (RAG) pipelines using LangChain, Qdrant, and HuggingFace embeddings for enterprise legal search.
* Fine-tuned open-weight LLMs (Llama-3, Mistral) using QLoRA and evaluated hallucination rates with RAGAS.
* Deployed containerized inference microservices on AWS ECS and FastAPI.

Junior ML Engineer — DataCraft Systems (2020 – 2022)
* Built named entity recognition (NER) and document layout parsing models using PyTorch and LayoutLMv3 for unstructured invoice extraction.

Skills & Stack
Python, PyTorch, LangChain, LangGraph, Qdrant, FAISS, HuggingFace, FastAPI, Docker, AWS, C++

Education
M.Tech in Artificial Intelligence — IIT Hyderabad (2020)
""",
    "cand_03_rohan_deshmukh.txt": """Rohan Deshmukh | Backend & Distributed Systems Developer
Contact: rohan.d@example.com

CORE COMPETENCIES
C++, Rust, Go, Node.js, TypeScript, PostgreSQL, PostGIS, Kafka, Kubernetes, Docker, gRPC

PROFESSIONAL HISTORY
Staff Backend Engineer at NexaPay (2021 - Present)
- Engineered ultra-low-latency payment routing microservices in C++20 and Go handling 18,000 TPS with p99 latency under 12ms.
- Implemented geospatial merchant indexing using PostgreSQL and PostGIS.

Software Engineer at MetroGrid (2018 - 2021)
- Built event-driven backend APIs in TypeScript and Node.js backed by Kafka and Redis.

ACADEMIC BACKGROUND
B.E. Information Technology, VJTI Mumbai
""",
    "cand_04_sneha_kulkarni.txt": """SNEHA KULKARNI
Full-Stack & Mobile Application Developer

PROFILE
Product-focused engineer specializing in cross-platform mobile apps and modern TypeScript web backends.

SKILLS
Frontend/Mobile: Flutter, Dart, React, Next.js, Tailwind CSS
Backend: TypeScript, Node.js, Prisma ORM, PostgreSQL, Firebase, Cloudinary
Tools: Git, Docker, GitHub Actions

PROJECTS & EXPERIENCE
Software Developer | CivicTech Solutions (2022 - Present)
- Built a citizen grievance redressal mobile platform using Flutter and a TypeScript/Prisma backend.
- Integrated automated email notifications, role-based admin dashboards, and Cloudinary media storage.

Frontend Developer | PixelForge Studio (2020 - 2022)
- Developed responsive SaaS dashboards in React and TypeScript.

EDUCATION
B.Tech Computer Science, MIT Aurangabad
""",
    "cand_05_vikram_singh.txt": """VIKRAM SINGH
Cloud DevOps & Platform Engineer

Summary: 6 years automating infrastructure, Kubernetes clusters, and CI/CD pipelines across multi-cloud environments.

Technical Proficiencies:
Terraform, Kubernetes (EKS, GKE), Docker, AWS, Azure, Jenkins, GitHub Actions, Prometheus, Grafana, Python, Linux

Work History:
1. Senior DevOps Engineer - InfraScale Cloud (2022 - Present)
   Managed multi-region AWS EKS clusters hosting 120+ microservices. Implemented GitOps via ArgoCD and reduced deployment failures by 60%.
2. Cloud Engineer - NetCore Systems (2019 - 2022)
   Automated VPC provisioning and IAM security policies using Terraform and Python boto3 scripts.

Education:
B.Tech Electronics & Telecommunication, NIT Nagpur
""",
    "cand_06_ananya_sharma.txt": """Ananya Sharma — Data Analyst & BI Specialist

Skills: SQL, Python (Pandas, NumPy, Matplotlib, Seaborn), Power BI, Tableau, Snowflake, Excel, A/B Testing

Experience:
Senior Business Data Analyst | RetailPulse (2022 - Present)
- Conducted exploratory data analysis (EDA) on customer churn and regional sales across 400+ retail outlets using Python and SQL.
- Built executive KPI dashboards in Power BI connected directly to Snowflake data marts.

Data Analyst | FinServe Corp (2020 - 2022)
- Automated weekly regulatory reporting pipelines using Pandas and SQL, saving 15 hours/week of manual effort.

Education:
B.Sc. in Statistics, Fergusson College, Pune
"""
}

EVAL_QUERIES = [
    {
        "query": "Which candidates have experience with Databricks, Delta Lake, and PySpark?",
        "relevant_candidates": ["cand_01_arjun_mehta.txt"]
    },
    {
        "query": "Find engineers skilled in C++ and low-latency backend microservices.",
        "relevant_candidates": ["cand_03_rohan_deshmukh.txt"]
    },
    {
        "query": "Who has built RAG pipelines using LangChain and vector databases?",
        "relevant_candidates": ["cand_02_priya_nair.txt"]
    },
    {
        "query": "Looking for someone who worked with Flutter, TypeScript, and Prisma.",
        "relevant_candidates": ["cand_04_sneha_kulkarni.txt"]
    },
    {
        "query": "Candidates with Snowflake experience for analytics or data engineering.",
        "relevant_candidates": ["cand_01_arjun_mehta.txt", "cand_06_ananya_sharma.txt"]
    },
    {
        "query": "Who manages Kubernetes clusters and Terraform infrastructure?",
        "relevant_candidates": ["cand_05_vikram_singh.txt"]
    }
]


SYNTHETIC_PROFILES = [
    {
        "role": "Quality Assurance Engineer",
        "skills": "Java, Selenium, Playwright, Cypress, Postman, TestNG, JUnit",
        "project": "automated regression and API testing for a fictional online service",
        "education": "Software Engineering",
    },
    {
        "role": "User Experience Designer",
        "skills": "Figma, usability testing, wireframing, prototyping, WCAG, journey mapping",
        "project": "an accessible self-service experience based on user research",
        "education": "Interaction Design",
    },
    {
        "role": "Cybersecurity Analyst",
        "skills": "Splunk, SIEM, incident response, threat hunting, endpoint monitoring, ISO 27001",
        "project": "a fictional security monitoring and incident documentation workflow",
        "education": "Cybersecurity",
    },
    {
        "role": "Android Application Developer",
        "skills": "Kotlin, Android SDK, Jetpack Compose, Espresso, Room, Gradle",
        "project": "an offline-first Android application for field service teams",
        "education": "Computer Science",
    },
    {
        "role": "ERP Functional Consultant",
        "skills": "SAP S/4HANA, SAP Fiori, Materials Management, Sales and Distribution, Finance",
        "project": "a fictional inventory and order-processing workflow",
        "education": "Information Systems",
    },
    {
        "role": "Network Engineer",
        "skills": "Cisco IOS, BGP, OSPF, VLAN, Wireshark, firewall administration",
        "project": "a resilient network design for a fictional multi-site organization",
        "education": "Network Engineering",
    },
    {
        "role": "Health Informatics Analyst",
        "skills": "HL7, FHIR, Epic, SNOMED CT, interoperability, healthcare data quality",
        "project": "a fictional clinical data exchange and validation workflow",
        "education": "Health Informatics",
    },
    {
        "role": "Geographic Information Systems Analyst",
        "skills": "ArcGIS, QGIS, spatial analysis, cartography, remote sensing, geodatabases",
        "project": "a fictional regional land-use and infrastructure mapping study",
        "education": "Geographic Information Systems",
    },
    {
        "role": "Embedded Systems Engineer",
        "skills": "Embedded C, ARM Cortex-M, FreeRTOS, SPI, I2C, JTAG",
        "project": "firmware for a fictional low-power environmental sensor",
        "education": "Electrical Engineering",
    },
    {
        "role": "Digital Marketing Analyst",
        "skills": "Google Analytics 4, Google Ads, SEO, Adobe Analytics, campaign measurement",
        "project": "a fictional campaign measurement and reporting workflow",
        "education": "Marketing Analytics",
    },
    {
        "role": "Technical Writer",
        "skills": "OpenAPI, Markdown, DITA, docs-as-code, Swagger, information architecture",
        "project": "a fictional API documentation portal with versioned release guides",
        "education": "Technical Communication",
    },
    {
        "role": "Supply Chain Analyst",
        "skills": "SAP IBP, demand planning, inventory optimization, S&OP, Oracle SCM",
        "project": "a fictional demand-planning process for a regional distribution network",
        "education": "Supply Chain Management",
    },
]


def generate_synthetic_resume(index: int) -> tuple[str, str]:
    profile = SYNTHETIC_PROFILES[(index - 1) % len(SYNTHETIC_PROFILES)]
    years = 2 + (index % 9)
    year_started = 2026 - years
    filename = f"synthetic_candidate_{index:03d}.txt"
    content = f"""Synthetic Candidate {index:03d}
{profile["role"]}

SUMMARY
Fictional candidate with {years} years of experience in {profile["role"].lower()} work.

TECHNICAL SKILLS
{profile["skills"]}

WORK EXPERIENCE
{profile["role"]} | Example Organization {index:03d} ({year_started} - Present)
- Contributed to {profile["project"]}.
- Documented procedures and collaborated with cross-functional project teams.

PROJECTS
- Delivered {profile["project"]}, adapting the work to a fictional team of {5 + index % 20} people.

EDUCATION
B.S. in {profile["education"]} | Example University
"""
    return filename, content


def main():
    parser = argparse.ArgumentParser(
        description="Create the sample resumes and deterministic fictional resume records."
    )
    parser.add_argument(
        "--count",
        type=int,
        default=100,
        help="total number of synthetic resumes to ensure exist (default: 100)",
    )
    args = parser.parse_args()
    if args.count < 0:
        parser.error("--count must be zero or greater")

    RESUMES_DIR.mkdir(parents=True, exist_ok=True)
    for filename, content in SAMPLE_RESUMES.items():
        sample_path = RESUMES_DIR / filename
        if not sample_path.exists():
            sample_path.write_text(content.strip(), encoding="utf-8")

    created = 0
    for index in range(1, args.count + 1):
        filename, content = generate_synthetic_resume(index)
        resume_path = RESUMES_DIR / filename
        if not resume_path.exists():
            resume_path.write_text(content.strip(), encoding="utf-8")
            created += 1

    EVAL_FILE.parent.mkdir(parents=True, exist_ok=True)
    if not EVAL_FILE.exists():
        EVAL_FILE.write_text(json.dumps(EVAL_QUERIES, indent=2), encoding="utf-8")

    resume_count = sum(
        file_path.suffix.lower() in {".txt", ".pdf"}
        for file_path in RESUMES_DIR.iterdir()
        if file_path.is_file()
    )
    print(f"Created {created} synthetic resumes in {RESUMES_DIR}.")
    print(f"Found {resume_count} resume files total.")
    print(f"Kept the evaluation set at {EVAL_FILE} unchanged if it already existed.")

if __name__ == "__main__":
    main()