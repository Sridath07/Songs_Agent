$ErrorActionPreference = "Stop"

$TaskName = "Meherr Reel Bot"
$Existing = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue

if ($null -eq $Existing) {
    Write-Host "Scheduled Task '$TaskName' is not registered." -ForegroundColor Yellow
    exit 0
}

try {
    Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
} catch {
}

Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
Write-Host "Scheduled Task '$TaskName' removed." -ForegroundColor Green
