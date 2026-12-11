# SEML : A Self-Enhanced Meta-Learning Framework for Few-Shot Action Recognition

PyTorch implementation of A Self-Enhanced Meta-Learning Framework for Few-Shot Action Recognition

## Prerequisites

### A. Datasets
<b>1-1.</b> Download official dataset using link. [[HMDB51](https://serre-lab.clps.brown.edu/resource/hmdb-a-large-human-motion-database/#Downloads)]
[[UCF101](https://www.crcv.ucf.edu/data/UCF101.php)]
[[SSv2-Small](https://www.qualcomm.com/developer/software/something-something-v-2-dataset)]  
<b>1-2.</b> Preprocess each dataset with following code.
```
python preprocess.py --dataset DATASET_NAME --source_dir Data_root
```

### B. Dependencies
```
pip install -r requirements.txt
```

### C. Training & Evaluating
<b>3-1.</b> Train each model like follows: 

Example code for training model 
```
# 1-shot: 
python run_train.py --method SEML --backbone ViT --learning_rate 0.001 --shot 1 --type tiny --de_level 0 --num_q 60 --num_workers 4 --tasks_per_batch 16 --dataset DATASET_NAME --num_gpus 1 

# 5-shot 
python run_train.py --method SEML --backbone ViT --learning_rate 0.001 --shot 5 --type flexible --de_level 1 --num_q 60 --num_workers 4 --tasks_per_batch 16 --dataset DATASET_NAME --num_gpus 1 
```

<b>3-2.</b> Evaluate each model 
```
python run_eval.py --method SEML --backbone ViT --shot 1 --num_q 60 --type tiny  --num_workers 4 --dataset DATASET_NAME -pc MODEL_PATH
```
Train each model follwing scripts or download pre-trained weights from (Baidu：https://pan.baidu.com/s/1J2r8AcRn-gQFV_f7Vj6T5w?pwd=a3um pw: a3um) 


## Acknowledgment
Our project references the codes in the following repos.

[[WaveCNets] ([Wavelet Integrated CNNs for Noise-Robust Image Classification](https://github.com/LiQiufu/WaveCNet.git))]

[[TEAM] ([Temporal Alignment-Free Video Matching for Few-shot Action Recognition](https://github.com/leesb7426/TEAM.git))]



