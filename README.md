# Tempo

Code for reproducing the Tempo paper's offline experiments on the four
recorded Tor benchmarks. 

## Dataset Availability

The datasets that support the findings of this study are publicly available at
<https://drive.google.com/file/d/11ZNE7HC_D3FW66xssKZZrQpJMb1JbgnV/view?usp=sharing>.

## Step

```bash
python -m mywf.unified_data build

python run.py train --dataset CW --device cuda:0 --output runs/tempo/cw
python run.py replay --run-dir runs/tempo/cw --device cuda:0
python run.py openworld-train --device cuda:0 --output runs/tempo/ow
python run.py openworld-replay --run-dir runs/tempo/ow --device cuda:0

python run.py ablate-loss --device cuda:0 --output runs/tempo/cw_ablation
python run.py sweep-epsilon --base-run runs/tempo/cw --device cuda:0 --output runs/tempo/cw_budget
python run.py compare-selection --run-dir runs/tempo/cw --device cuda:0 --output results/selection
python run.py timing-e2e --our-run runs/tempo/cw --device cuda:0 --output results/tempo_time.json
```
