param([Parameter(Mandatory=$true)][string]$DocumentPath)
$ErrorActionPreference = 'Stop'
$resolvedDocument = (Resolve-Path -LiteralPath $DocumentPath).Path
$outputPdf = [System.IO.Path]::ChangeExtension($resolvedDocument, '.pdf')
$wordApp = $null
$wordDocument = $null
try {
    $wordApp = New-Object -ComObject Word.Application
    $wordApp.Visible = $false
    $wordApp.DisplayAlerts = 0
    $wordDocument = $wordApp.Documents.Open($resolvedDocument, $false, $true)
    $wordDocument.Repaginate()
    $wordDocument.ExportAsFixedFormat($outputPdf, 17)
    Write-Output $outputPdf
}
finally {
    $noSave = 0
    if ($null -ne $wordDocument) {
        $wordDocument.Close([ref]$noSave)
        [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($wordDocument)
    }
    if ($null -ne $wordApp) {
        $wordApp.Quit([ref]$noSave)
        [void][System.Runtime.InteropServices.Marshal]::ReleaseComObject($wordApp)
    }
}
