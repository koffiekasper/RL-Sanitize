# RL-Sanitize
RL-Sanitize is a research-oriented framework that explores ways in which RL-Driven data augmentation can modify a graph to increase the performance of an already trained downstream classification model.


## Installation
1. Initialize and activate a fresh Python 3.12 virtual environment.
2. Run the following commands:

```
pip install -r requirements.txt
pip install pyg-lib torch-scatter torch-sparse torch-cluster torch-spline-conv -f https://data.pyg.org/whl/torch-2.8.0+cpu.html
```

## Running the project
`python main.py --config ./configs/config.ini`
Adjust the configuration file to your experimental requirements.