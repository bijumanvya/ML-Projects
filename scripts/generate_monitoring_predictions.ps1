$ErrorActionPreference = "Stop"

# Generate API traffic by sampling realistic feature combinations from the
# master training dataset. This is a monitoring-pipeline test, not production data.
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$DatasetPath = Join-Path $ProjectRoot "data\master_stroke_training_data.csv"
$ApiUrl = "http://localhost:8000/predict"
$RequestCount = 200

if (-not (Test-Path $DatasetPath)) {
    throw "Training dataset not found: $DatasetPath"
}

$Rows = @(Import-Csv -Path $DatasetPath)
if ($Rows.Count -lt $RequestCount) {
    throw "Dataset has only $($Rows.Count) rows; at least $RequestCount are required."
}

$RequiredColumns = @(
    "age", "hypertension", "heart_disease", "avg_glucose_level", "bmi",
    "gender_Male", "ever_married_Yes",
    "work_type_Never_worked", "work_type_Private",
    "work_type_Self-employed", "work_type_children",
    "Residence_type_Urban",
    "smoking_status_formerly smoked",
    "smoking_status_never smoked",
    "smoking_status_smokes"
)

foreach ($Column in $RequiredColumns) {
    if (-not ($Rows[0].PSObject.Properties.Name -contains $Column)) {
        throw "Required column '$Column' is missing from the master dataset."
    }
}

# Sample without replacement to get 200 varied records.
$Sample = @($Rows | Get-Random -Count $RequestCount)

$SuccessCount = 0
$FailureCount = 0

foreach ($Row in $Sample) {
    $Gender = if ([int]$Row.gender_Male -eq 1) { "Male" } else { "Female" }
    $EverMarried = if ([int]$Row.ever_married_Yes -eq 1) { "Yes" } else { "No" }

    if ([int]$Row.work_type_Never_worked -eq 1) {
        $WorkType = "Never_worked"
    }
    elseif ([int]$Row.work_type_Private -eq 1) {
        $WorkType = "Private"
    }
    elseif ([int]$Row.'work_type_Self-employed' -eq 1) {
        $WorkType = "Self-employed"
    }
    elseif ([int]$Row.work_type_children -eq 1) {
        $WorkType = "children"
    }
    else {
        $WorkType = "Govt_job"
    }

    $ResidenceType = if ([int]$Row.Residence_type_Urban -eq 1) { "Urban" } else { "Rural" }

    if ([int]$Row.'smoking_status_formerly smoked' -eq 1) {
        $SmokingStatus = "formerly smoked"
    }
    elseif ([int]$Row.'smoking_status_never smoked' -eq 1) {
        $SmokingStatus = "never smoked"
    }
    elseif ([int]$Row.smoking_status_smokes -eq 1) {
        $SmokingStatus = "smokes"
    }
    else {
        $SmokingStatus = "Unknown"
    }

    $Body = @{
        gender = $Gender
        age = [double]::Parse($Row.age, [Globalization.CultureInfo]::InvariantCulture)
        hypertension = [int]$Row.hypertension
        heart_disease = [int]$Row.heart_disease
        ever_married = $EverMarried
        work_type = $WorkType
        Residence_type = $ResidenceType
        avg_glucose_level = [double]::Parse($Row.avg_glucose_level, [Globalization.CultureInfo]::InvariantCulture)
        bmi = [double]::Parse($Row.bmi, [Globalization.CultureInfo]::InvariantCulture)
        smoking_status = $SmokingStatus
    } | ConvertTo-Json -Depth 4

    try {
        $null = Invoke-RestMethod -Uri $ApiUrl -Method Post `
            -ContentType "application/json" -Body $Body -TimeoutSec 15
        $SuccessCount++
    }
    catch {
        $FailureCount++
        Write-Warning "Prediction request failed: $($_.Exception.Message)"
    }
}

Write-Host ""
Write-Host "Monitoring traffic generation completed."
Write-Host "Requests attempted : $RequestCount"
Write-Host "Successful         : $SuccessCount"
Write-Host "Failed             : $FailureCount"
Write-Host "API endpoint       : $ApiUrl"

if ($FailureCount -gt 0) {
    throw "Some requests failed. Check the API/container logs before running PSI analysis."
}
