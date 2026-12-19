$env:KMP_DUPLICATE_LIB_OK = "TRUE"
$py = if ($env:CED_PYTHON) { $env:CED_PYTHON } else { "python" }
$wd = Split-Path -Parent $MyInvocation.MyCommand.Path
Start-Process -FilePath $py -ArgumentList "chat_server.py" -WorkingDirectory $wd -WindowStyle Hidden
Start-Sleep -Seconds 45
Start-Process "http://127.0.0.1:7860"
