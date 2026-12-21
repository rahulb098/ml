if (!$u) { $u = Read-Host "GitHub username" }
$d = "$env:TEMP\ml-setup"
Remove-Item $d -Recurse -Force -ErrorAction 0
New-Item -ItemType Directory -Path $d | Out-Null
$z = "$d\ml.zip"
Invoke-WebRequest "https://github.com/rahulb098/ml/archive/refs/heads/main.zip" -OutFile $z
Expand-Archive $z -DestinationPath $d -Force
$src = "$d\ml-main"
Remove-Item "$src\setup.ps1" -Force -ErrorAction 0
Get-ChildItem "$src\r*.ps1" | ForEach-Object {
    (Get-Content $_.FullName -Raw) -replace 'rahulb098', $u | Set-Content $_.FullName -NoNewline
}
Push-Location $src
git init
git branch -M main
$id = gh api user --jq .id
git config user.name $u
git config user.email "$id+$u@users.noreply.github.com"
git add .
git commit -m "init"
gh repo create "$u/ml" --public --source=. --remote=origin --push
gh api -X POST "repos/$u/ml/pages" -f "source[branch]=main" -f "source[path]=/"
Pop-Location
Remove-Item $d -Recurse -Force -ErrorAction 0
Write-Host "Done! Wait ~1 min, then run: irm $u.github.io/ml/r1.ps1|iex"
