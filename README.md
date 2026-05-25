# Learning Simple Control Tasks with Zero Reward

This repository is the official implementation of
*Learning Simple Control Tasks with Zero Reward*.

## Requirements

To install requirements:

```setup
pip install -r requirements.txt
```

## Training

To train the WATCHER model in the paper, run this command:

```train
python train.py
```

To train the DDPG+HER baseline, run

```train
python baseline.py
```

## Evaluation

To evaluate the WATCHER model, run:

```eval
python eval.py model.pt
```

To evaluate the DDPG+HER baseline, run:

```eval
python eval.py baseline.zip
```

## Pre-trained Models

The `model.pt` file in this repository is the pre-trained WATCHER model.

## Results

Below is the training curve of our model compared to the baseline:
![](./results.png)

