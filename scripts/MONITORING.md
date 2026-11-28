# Monitoring

The API records request features, predicted class, and stroke probability in `artifacts/prediction_monitoring_log.csv`. It returns a `prediction_id` for each successful prediction; retain that ID if a verified outcome will be reported later. The log contains health-related data, so protect the artifacts directory and avoid sharing it publicly.

## API health

- `GET /health` reports whether the API and model are available.
- `GET /metrics` reports process uptime, request count, HTTP error count, average request latency, and the last request time. These counters are in memory and reset when the API restarts.

## Record a verified outcome

Only submit an outcome when it is available and verified. Outcome feedback is disabled unless `MLOPS_OUTCOME_API_TOKEN` is configured before the API starts. Set a private token in the server's environment and keep it secret:

```powershell
$env:MLOPS_OUTCOME_API_TOKEN = "<your-private-token>"
```

Use the ID returned by `/predict` and send the same token in the request header:

```powershell
$feedback = @{ prediction_id = "<prediction-id-from-response>"; stroke = 1 } | ConvertTo-Json
$headers = @{ "X-Monitoring-Token" = $env:MLOPS_OUTCOME_API_TOKEN }
Invoke-RestMethod -Uri "http://localhost:8000/outcomes" -Method Post -ContentType "application/json" -Headers $headers -Body $feedback
```

Use `stroke = 0` when the verified outcome is no stroke. The endpoint accepts one outcome per prediction ID and stores labels in `artifacts/prediction_outcomes.csv`.

## Run offline monitoring

For Docker deployments, analyze the files inside the API container:

```powershell
docker exec stroke-api-container python scripts/monitoring.py --analyze
```

The report is saved under `/app/artifacts/eval` inside the container. For a local Python deployment, run this from the project root instead:

```powershell
python .\scripts\monitoring.py --analyze
```

The JSON report is saved under `artifacts/eval`. It includes input-feature PSI, prediction-probability PSI, schema/null/range/category checks, and configured threshold alerts. If verified outcomes exist, it also includes ROC-AUC, precision, sensitivity/recall, specificity, false-negative rate, F1, confusion counts, and metrics by gender and age group. Subgroups smaller than 10 labeled cases are omitted. Performance and subgroup metrics are unavailable until outcomes have been recorded.

Prediction-probability drift uses the current model's scores on the master training dataset as its reference distribution. It indicates distribution change, not model accuracy. Outcome-based metrics require representative, correctly labeled follow-up data; review alerts clinically before acting or retraining.
