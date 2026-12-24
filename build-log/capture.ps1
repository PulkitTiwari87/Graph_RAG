# Saves a picture of the Hivedesk window (only that window) every N seconds, for the build video.
# Stop with Ctrl+C. Minimised windows are skipped.
param([int]$Every = 45, [int]$MaxFrames = 600)
Add-Type -AssemblyName System.Drawing
Add-Type @"
using System;
using System.Runtime.InteropServices;
public static class Win {
  [StructLayout(LayoutKind.Sequential)] public struct RECT { public int L, T, R, B; }
  [DllImport("user32.dll")] public static extern bool GetWindowRect(IntPtr h, out RECT r);
  [DllImport("user32.dll")] public static extern bool PrintWindow(IntPtr h, IntPtr dc, uint flags);
  [DllImport("user32.dll")] public static extern bool IsIconic(IntPtr h);
  [DllImport("user32.dll")] public static extern bool SetProcessDPIAware();
}
"@
[void][Win]::SetProcessDPIAware()
$dir = Join-Path $PSScriptRoot 'frames'
New-Item -ItemType Directory -Force $dir | Out-Null
for ($i = 0; $i -lt $MaxFrames; $i++) {
  $p = Get-Process electron, Hivedesk -ErrorAction SilentlyContinue | Where-Object { $_.MainWindowTitle -eq 'Hivedesk' } | Select-Object -First 1
  if ($p -and -not [Win]::IsIconic($p.MainWindowHandle)) {
    $r = New-Object Win+RECT
    [void][Win]::GetWindowRect($p.MainWindowHandle, [ref]$r)
    if ($r.R -gt $r.L -and $r.B -gt $r.T) {
      $bmp = New-Object System.Drawing.Bitmap ($r.R - $r.L), ($r.B - $r.T)
      $g = [System.Drawing.Graphics]::FromImage($bmp)
      $dc = $g.GetHdc()
      [void][Win]::PrintWindow($p.MainWindowHandle, $dc, 2)
      $g.ReleaseHdc($dc); $g.Dispose()
      $file = Join-Path $dir ((Get-Date -Format 'yyyyMMdd-HHmmss') + '.png')
      $bmp.Save($file, [System.Drawing.Imaging.ImageFormat]::Png); $bmp.Dispose()
      Write-Host "saved $file"
    }
  }
  Start-Sleep -Seconds $Every
}
