# Healthcare Appointment Intelligence System

An interactive **Healthcare Appointment Intelligence System** built with **Streamlit**, **Pandas**, **Scikit-learn**, **Plotly**, and **SQLite** to analyze clinic attendance, diagnose booking lead-time bottlenecks, and prioritize patient outreach using machine learning no-show risk scoring.

App Link: https://healthcare-appointment-intelligence-luh.streamlit.app/

## Key Features

- **Light Clinical UI & Cohort Filtering:** Filter appointments dynamically by specialty department, patient age group, reminder channel, visit outcome, and appointment date window.
- **Clinic Flow & Attendance Analytics:** Track scheduled visits, attendance rate, no-show rate, cancellation rate, average booking lead time, specialty-level breakdowns, and monthly trends.
- **Lead-Time & Schedule Diagnostics:** Identify how booking-to-visit wait windows, day of week, and operating hours affect missed appointments.
- **ML Patient Outreach Triage:** Train and compare classification models (**Random Forest Classifier** or **Logistic Regression**) to score no-show probabilities, segment patients into **High**, **Medium**, and **Low** risk tiers, inspect top risk drivers, and log triage runs in SQLite.
- **Data Validation, Ingestion & Export:** Validate incoming CSV datasets, ingest new clinic records into SQLite, inspect rejected rows, reset to the synthetic sample cohort, and export filtered cohorts as CSV.

## Tech Stack

- **Frontend / Dashboard:** Streamlit + custom light clinical styling (`#0F766E` primary, `#F6F9FB` background) + `.streamlit/config.toml`
- **Data & Analytics:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Visualizations:** Plotly Express & Plotly Graph Objects
- **Persistence:** SQLite (`src/database.py`)

## Project Structure

```text
healthcare-appointment-intelligence/
├── .streamlit/
│   └── config.toml              # Streamlit theme & server configuration
├── data/
│   └── sample_appointments.csv  # Sample clinic appointment dataset (6,000 records)
├── src/
│   ├── appointment_analytics.py # KPIs, department summaries, trends & schedule drivers
│   ├── data_validation.py       # Schema & record validation logic
│   ├── database.py              # SQLite persistence & audit logging
│   ├── no_show_model.py         # Model training, evaluation, scoring & risk tiers
│   └── ui_theme.py              # Shared UI styling helpers
├── app.py                       # Main Streamlit application entry point
├── requirements.txt             # Python dependencies
└── README.md
