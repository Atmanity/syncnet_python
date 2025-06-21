- Test datasets
```
PYTHONPATH=./ python tools/test_datasets.py
```

- Visualize dataset
```
PYTHONPATH=./ python tools/validate_dataset.py RAVDESS
PYTHONPATH=./ python tools/validate_dataset.py HDTF
```

- Train
```
bash scripts/train.sh
```