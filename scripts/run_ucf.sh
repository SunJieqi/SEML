### ViT
# 1-shot
python run_train.py --method SEML --backbone ViT --learning_rate 0.001 --shot 1 --type tiny --num_q 60 --num_workers 4 --tasks_per_batch 16 --dataset ucf101_FSAR --num_gpus 1 -r

# 5-shot
python run_train.py --method SEML --backbone ViT --learning_rate 0.001 --shot 5 --type flexible --de_level 0 --num_q 60 --num_workers 4 --tasks_per_batch 16 --dataset ucf101_FSAR --num_gpus 1 
