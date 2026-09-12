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

### Estimated operational impact

The dashboard includes a planning estimate that avoids treating each telemetry
row as a confirmed incident. For each attack type and severity, it calculates:

```text
Estimated incidents = log events / assumed events per incident
Estimated downtime = estimated incidents x downtime hours per incident x attack-type multiplier
Recovery cost = downtime hours x business cost per hour
				 + incident-response hours x response-team hourly rate
```

The starting assumptions are illustrative and editable in the dashboard:

| Severity | Events per incident | Downtime hours | Response hours |
| --- | ---: | ---: | ---: |
| High | 25 | 8 | 12 |
| Medium | 50 | 4 | 6 |
| Low | 100 | 1 | 2 |

The default business cost is `INR 830,000` per downtime hour and the response-
team rate is `INR 14,525` per hour. These values use an illustrative conversion
of `1 USD = INR 83` from the earlier defaults. Attack-type multipliers start at
`1.2` for DDoS, `1.1` for Intrusion, and `1.0` for Malware. Replace these
values with organization-specific incident history, finance assumptions, and
staffing rates before using the estimate for planning or reporting.

## Financial-loss module

Run the standalone financial-loss estimate with:

```powershell
python financial_loss_module.py
```

Export the attack-type and severity detail table with:

```powershell
python financial_loss_module.py --output financial_loss_estimates.csv
```

The module reports all financial values in INR. It reuses the incident-
normalization and recovery-cost model, then adds severity-based estimates for
legal/compliance work, customer notification, and remediation. The result is a
potential-loss planning model, not an audit of actual financial loss. Replace the assumptions in
`financial_loss_module.py` with organization-specific values before using it
for budgeting, reporting, or risk decisions.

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

