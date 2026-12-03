$ErrorActionPreference = "Stop"

$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$StartScript = Join-Path $ProjectRoot "start_bot.ps1"
$TaskName = "Meherr Reel Bot"

if (-not (Test-Path $StartScript)) {
    throw "start_bot.ps1 not found at $StartScript"
}

$ConfigFile = Join-Path $ProjectRoot "config\server.json"
if (-not (Test-Path $ConfigFile)) {
    Write-Warning "config\server.json not found yet. Run 'python setup_bot.py' before starting the task."
}

$CurrentUser = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name

$Trigger = New-ScheduledTaskTrigger -AtLogOn -User $CurrentUser
$Trigger.Delay = "PT5S"
$Action = New-ScheduledTaskAction `
    -Execute "powershell.exe" `
    -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$StartScript`"" `
    -WorkingDirectory $ProjectRoot

$Settings = New-ScheduledTaskSettingsSet `
    -AllowStartIfOnBatteries `
    -DontStopIfGoingOnBatteries `
    -StartWhenAvailable `
    -RestartCount 3 `
    -RestartInterval (New-TimeSpan -Minutes 1) `
    -ExecutionTimeLimit (New-TimeSpan -Seconds 0) `
    -MultipleInstances IgnoreNew

$Principal = New-ScheduledTaskPrincipal `
    -UserId $CurrentUser `
    -LogonType Interactive `
    -RunLevel Limited

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger $Trigger `
    -Settings $Settings `
    -Principal $Principal `
    -Description "Starts Meherr Reel Studio Telegram Bot on Windows logon." `
    -Force | Out-Null

Write-Host "Scheduled Task '$TaskName' registered for $CurrentUser." -ForegroundColor Green
Write-Host "Manual start: Start-ScheduledTask -TaskName '$TaskName'"
Write-Host "Manual stop:  Stop-ScheduledTask -TaskName '$TaskName'"
