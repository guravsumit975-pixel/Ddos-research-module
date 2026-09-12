# Cybersecurity Attack Analysis and Prediction

This project contains reusable analysis and machine-learning modules for
`cybersecurity_attacks.csv` (40,000 records and 25 fields).

## Setup on another device

Install Python 3.11 or newer, copy or clone this project, open a terminal in
the project folder, and create a local virtual environment:

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The environment is local to each device and should not be copied between
operating systems. Dependency versions are recorded in `requirements.txt`.

## Analysis module

Print a dataset summary and attack-type counts:

```powershell
python analysis_module.py
python analysis_module.py --trends
python analysis_module.py --count-column "Severity Level"
```

The reusable functions include `load_data`, `dataset_summary`,
`category_counts`, `monthly_attack_trends`, and `filter_attacks`.

## Machine-learning module

Train and save a logistic-regression classifier for `Attack Type`:

```powershell
python ml_module.py
```

This creates `attack_type_model.joblib` and `model_metrics.json`. Numeric
features are imputed and scaled; categorical features are imputed and
one-hot encoded. The evaluation uses a stratified 80/20 holdout split.

## Interactive UI

Start the dashboard from the project folder:

```bash
python -m streamlit run app.py
```

Then open the local URL shown by Streamlit, usually `http://localhost:8501`.
To open it from another device on the same network, run:

```bash
python -m streamlit run app.py --server.address 0.0.0.0
```

Use the host device's local IP address and port 8501 in the other device's
browser. Firewall and network settings may need to allow that port.

The sidebar supports multi-select filters for attack type, severity, protocol,
action, and network segment, plus anomaly-score and IP search filters. Results
can be downloaded as CSV. The prediction panel uses the saved model to return
an attack type and class probabilities for a manually entered event.

Timestamp
Source IP Address
Destination IP Address
Source Port
Destination Port
Protocol
Packet Length
Packet Type
Traffic Type
Payload Data
Malware Indicators
Anomaly Scores
Alerts/Warnings
Attack Type
Attack Signature
Action Taken
Severity Level
User Information
Device Information
Network Segment
Geo-location Data
Proxy Information
Firewall Logs
IDS/IPS Alerts
Log Source

