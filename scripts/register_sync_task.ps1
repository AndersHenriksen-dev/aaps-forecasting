# Registers a Windows scheduled task that keeps this project's Nightscout mirror current.
#
# The task starts daily and at every logon, and runs `aapsml sync --min-days N --retrain`,
# which only syncs when the last successful sync is at least N days old. So:
#   - the sync happens about every N days;
#   - a run missed while the PC was off happens at the next logon or daily start;
#   - a run that failed (e.g. no internet) is retried at the next start, because only
#     successful syncs are recorded;
#   - after each successful sync, every analysis is rerun and the figures refreshed (aapsml retrain)
#     and headline metrics are appended to reports/history.csv.
# It runs as the current user while logged on (no stored password); pythonw.exe means no
# console window. Output goes to data/sync.log.
#
#   powershell -ExecutionPolicy Bypass -File scripts/register_sync_task.ps1 [-EveryDays 7]
#   Unregister-ScheduledTask -TaskName "AAPS Nightscout sync" -Confirm:$false   # to remove

param(
    [string]$TaskName = "AAPS Nightscout sync",
    [int]$EveryDays = 7,
    [string]$DailyAt = "10:00"
)

$project = Split-Path -Parent $PSScriptRoot
$pythonw = Join-Path $project ".venv\Scripts\pythonw.exe"
if (-not (Test-Path $pythonw)) { throw "Virtual environment not found: $pythonw" }

$action = New-ScheduledTaskAction -Execute $pythonw -Argument "-m aapsml.cli sync --min-days $EveryDays --retrain" -WorkingDirectory $project
$daily = New-ScheduledTaskTrigger -Daily -At $DailyAt
$logon = New-ScheduledTaskTrigger -AtLogOn -User "$env:USERDOMAIN\$env:USERNAME"
$logon.Delay = "PT5M"  # give the network a few minutes after logon
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
    -ExecutionTimeLimit (New-TimeSpan -Hours 1) -MultipleInstances IgnoreNew

Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger @($daily, $logon) -Settings $settings `
    -Description "Mirror new Nightscout data for the AAPS forecasting project every $EveryDays days, catching up after missed runs, and warn if uploads stopped." -Force |
    Select-Object TaskName, State
