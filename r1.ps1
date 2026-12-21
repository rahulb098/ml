irm rahulb098.github.io/ml/training_data.csv -o training_data.csv
irm rahulb098.github.io/ml/1.py -o 1.py
cat 1.py
py -3.11 1.py 2>$null; if ($LASTEXITCODE) { python 1.py }
