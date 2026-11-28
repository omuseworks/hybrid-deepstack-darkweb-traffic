# Hybrid DeepStack: sample data and code

Companion material for "Explainable Hybrid Tabular Transformers for Multi-Class Malicious Traffic Detection in the Darkweb".

## Contents

| File | Description |
|---|---|
| `sample_1000_flows.csv` | Stratified sample of 1,000 labelled flows from the 66,352-flow ground-truth set, 200 per class (Browse, Credential-attack, Reconnaissance, C2-beacon, Exfiltration), drawn with random seed 42 |
| `clean_traffic_rerun.py` | Full training, calibration, statistical testing, robustness and explainability pipeline, with the seeds and hyperparameters used in the paper |
| `prepare_augmentation.py` | Obfuscation-morphing script (Tor cell padding, obfs4, WTF-PAD feature-space transforms) and CIC-Darknet2020 mapping |
| `requirements.txt` | Python dependencies |

## Columns

Each row is one TCP flow observed at an author-operated honeypot reached only over Tor (`network_source` = 1) or I2P (`network_source` = 2). The flow-statistic columns (packet counts, byte totals, rates, inter-arrival times, packet sizes, TCP flag counts, byte ratios) are the model inputs. `Label` is derived from the HTTP request semantics and is disjoint from the inputs. `pcap_file`, `flow_start`, `flow_end`, `burst_id` and `burst_id_orig` define the time-ordered, burst hold-out and capture hold-out splits. No IP addresses, URIs or payloads are included.

## Running

```
pip install -r requirements.txt
python clean_traffic_rerun.py --data labeled_flows_groundtruth.csv --out results_gt
```

The sample shows the data format and class definitions. The reported results require the full set; a 1,000-flow sample will not reproduce them.

## Full dataset

The full labelled set of 66,352 flows is available from the corresponding author on reasonable request (felixetyang54@gmail.com).
